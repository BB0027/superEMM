"""Closed-loop MuJoCo physics simulator and HD video renderer for
Environment-aware Motion Matching (EMM) + SuperMimic on Unitree G1 29-DoF.

Physical fidelity guarantees:
  - Uses the exact compiled MjSpec, actuators, PD gains, collision bodies,
    default joint pose, action scales, sim_dt (0.005s), and decimation (4 -> 50Hz)
    from mjlab's SuperMimic-GenCoord-G1 environment.
  - All obstacles (pillars, corridor walls, moving spheres, overhead beams) are
    added as REAL rigid-body colliders (contype=1, conaffinity=1) in MuJoCo.
  - DReCon-style closed-loop sync: EMM queries real physical robot pose/velocities
    at 6.25 Hz and feeds Inertialized 0.9s future reference windows (10 frames,
    stride 5) into SuperMimic's proprio+history-10 MultiEncoderAE actor at 50 Hz.
  - Collision count and stability are measured directly from MuJoCo contact data.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco as mj
import numpy as np
import torch
from tensordict import TensorDict

# Ensure local modules & supermimic are importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mjlab.tasks  # noqa: F401
import supermimic.tasks  # noqa: F401
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse
import re

def resolve_matching_names_values(spec: dict, names: list[str]):
    idxs, matched, vals = [], [], []
    for i, n in enumerate(names):
        for pat, v in spec.items():
            if re.fullmatch(pat, n):
                idxs.append(i); matched.append(n); vals.append(v); break
    return idxs, matched, vals
from supermimic.models import MultiEncoderAE
from supermimic.representations import (
    GenCoordRepresentation,
    NUM_GOAL_FRAMES,
    GOAL_FRAME_STRIDE,
    assemble_anchor_window,
)
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
from supermimic.tasks.task_spec import build_actor_obs_td, resolve_task_specs

from emm_planner import (
    BoxObstacle,
    DiskObstacle,
    EMMConfig,
    EMMPlanner,
    _yaw_from_quat_wxyz,
    make_goal_target,
)
from lidar_perception import (
    LidarLocalMap,
    LivoxMid360Config,
    LocalMapConfig,
    SimLivoxMid360,
)

ROOT_DIR = Path(os.environ.get("SUPEREMM_ROOT", Path(__file__).resolve().parent.parent))
PACKED_DIR = Path(os.environ.get("PACKED_DIR", ROOT_DIR / "data" / "g1_emm_packed"))
EMM_DB_PATH = Path(os.environ.get("EMM_DB_PATH", ROOT_DIR / "data" / "emm_db.npz"))
JOINT_NAMES = json.loads((PACKED_DIR / "joint_names.json").read_text())


@dataclass
class MovingDiskSpec:
    name: str
    radius: float
    z_center: float
    pos_fn: Callable[[float], tuple[float, float]]
    vel_fn: Callable[[float], tuple[float, float]]
    rgba: tuple[float, float, float, float] = (0.92, 0.22, 0.18, 1.0)


@dataclass
class ScenarioSpec:
    id: str
    title: str
    subtitle: str
    duration_s: float
    goal_xy: tuple[float, float]
    target_speed: float
    start_xy: tuple[float, float] = (0.0, 0.0)
    start_yaw: float = 0.0
    static_disks: list[DiskObstacle] = field(default_factory=list)
    static_boxes: list[BoxObstacle] = field(default_factory=list)
    moving_disks: list[MovingDiskSpec] = field(default_factory=list)
    emm_cfg: EMMConfig = field(default_factory=EMMConfig)
    cam_distance: float = 3.8
    cam_elevation: float = -22.0
    cam_azimuth: float = 128.0
    search_every: int = 8  # 6.25 Hz @ 50 Hz control


def build_scenarios(enable_env: bool = True) -> dict[str, ScenarioSpec]:
    """Define the 4 showcase physics scenarios."""
    # 1. Pillar Slalom (Baseline MM vs EMM + SuperMimic)
    slalom_disks = [
        DiskObstacle(2.15, 0.16, 0.25, z_min=0.0, z_max=1.7, name="obs_p1"),
        DiskObstacle(4.15, -0.32, 0.25, z_min=0.0, z_max=1.7, name="obs_p2"),
        DiskObstacle(6.15, 0.24, 0.25, z_min=0.0, z_max=1.7, name="obs_p3"),
        DiskObstacle(8.15, -0.24, 0.25, z_min=0.0, z_max=1.7, name="obs_p4"),
    ]
    slalom_cfg = EMMConfig(
        enable_env=enable_env,
        barrier_threshold=0.42,
        w_env_base=6.0,
        extra_safety_margin=0.08,
        evasion=0.02,
        anticipation=1.5,
        w_pos=2.8,
        w_upright=1.8,
        stay_bonus=1.4, min_commit_frames=12, env_interrupt_thresh=0.45,
    )

    # 2. Narrow Corridor Squeeze (offset start -> funnel -> 1.12m narrow glass passage -> open)
    corridor_boxes = [
        BoxObstacle(0.9, 1.8, 0.85, 1.45, 0.0, 1.5, False, "obs_wall_fl"),
        BoxObstacle(0.9, 1.8, -1.45, -0.85, 0.0, 1.5, False, "obs_wall_fr"),
        BoxObstacle(1.8, 4.4, 0.56, 1.45, 0.0, 1.5, False, "obs_wall_nl"),
        BoxObstacle(1.8, 4.4, -1.45, -0.56, 0.0, 1.5, False, "obs_wall_nr"),
        BoxObstacle(4.4, 5.3, 0.85, 1.45, 0.0, 1.5, False, "obs_wall_ol"),
        BoxObstacle(4.4, 5.3, -1.45, -0.85, 0.0, 1.5, False, "obs_wall_or"),
    ]
    corridor_cfg = EMMConfig(
        enable_env=enable_env,
        barrier_threshold=0.28,
        w_env_base=4.2,
        extra_safety_margin=0.05,
        evasion=0.02,
        anticipation=1.0,
        w_pos=2.0,
        w_upright=1.8,
        stay_bonus=2.0, min_commit_frames=18, env_interrupt_thresh=0.8,
    )

    # 3. Dynamic Moving Obstacles Dodge (zero user input; rigid red sphere approaches smoothly)
    def ball1_pos(t: float) -> tuple[float, float]:
        return (3.15 - 0.62 * t, 0.08)

    def ball1_vel(t: float) -> tuple[float, float]:
        return (-0.62, 0.0)

    def ball2_pos(t: float) -> tuple[float, float]:
        # Second ball approaches from front-right after t=3.2s
        if t < 3.2:
            return (3.8, -1.6)
        dt2 = t - 3.2
        return (3.2 - 0.68 * dt2, -1.2 + 0.30 * dt2)

    def ball2_vel(t: float) -> tuple[float, float]:
        if t < 3.2:
            return (0.0, 0.0)
        return (-0.68, 0.30)

    dyn_cfg = EMMConfig(
        enable_env=enable_env,
        barrier_threshold=0.85,
        w_env_base=14.0,
        env_time_weights=(1.5, 1.3, 0.9, 0.5),
        extra_safety_margin=0.18,
        evasion=0.01,
        anticipation=2.0,
        w_pos=0.30,
        w_upright=1.8,
        stay_bonus=1.4, min_commit_frames=12, env_interrupt_thresh=0.30,
    )

    # 4. Overhead Low Beam (translucent amber-red ceiling z=1.10..1.24m, clear side camera!)
    beam_boxes = [
        BoxObstacle(1.5, 3.0, -1.35, 1.35, 1.10, 1.24, True, "obs_ceiling_beam"),
        BoxObstacle(1.5, 1.66, 1.35, 1.52, 0.0, 1.26, False, "obs_beam_post_fl"),
        BoxObstacle(1.5, 1.66, -1.52, -1.35, 0.0, 1.26, False, "obs_beam_post_fr"),
        BoxObstacle(2.84, 3.0, 1.35, 1.52, 0.0, 1.26, False, "obs_beam_post_bl"),
        BoxObstacle(2.84, 3.0, -1.52, -1.35, 0.0, 1.26, False, "obs_beam_post_br"),
    ]
    beam_cfg = EMMConfig(
        enable_env=enable_env,
        barrier_threshold=0.25,
        w_env_base=3.5,
        extra_safety_margin=0.02,
        ceiling_margin=0.08,
        ceiling_penalty_scale=95.0,
        w_pos=2.0,
        w_upright=5.0,
        stay_bonus=1.4, min_commit_frames=14, env_interrupt_thresh=0.6,
    )

    return {
        "slalom": ScenarioSpec(
            id="slalom",
            title="Pillar Slalom Navigation",
            subtitle="Straight forward command only — autonomous weaving",
            duration_s=9.5,
            goal_xy=(9.5, 0.0),
            target_speed=1.15,
            static_disks=slalom_disks,
            emm_cfg=slalom_cfg,
            cam_distance=4.4,
            cam_elevation=-25.0,
            cam_azimuth=146.0,
        ),
        "corridor": ScenarioSpec(
            id="corridor",
            title="Narrow Corridor (1.12 m)",
            subtitle="Offset straight command into narrow glass passage",
            duration_s=9.0,
            goal_xy=(8.5, 0.35),
            start_xy=(0.0, 0.35),
            target_speed=1.05,
            static_boxes=corridor_boxes,
            emm_cfg=corridor_cfg,
            cam_distance=4.2,
            cam_elevation=-28.0,
            cam_azimuth=142.0,
        ),
        "dynamic_dodge": ScenarioSpec(
            id="dynamic_dodge",
            title="Dynamic Moving Obstacles",
            subtitle="Zero user input — autonomous evasive stepping",
            duration_s=8.0,
            goal_xy=(0.0, 0.0),
            target_speed=0.0,
            moving_disks=[
                MovingDiskSpec("obs_dyn_1", 0.30, 0.85, ball1_pos, ball1_vel, (0.94, 0.22, 0.18, 1.0)),
                MovingDiskSpec("obs_dyn_2", 0.28, 0.85, ball2_pos, ball2_vel, (0.95, 0.48, 0.12, 1.0)),
            ],
            emm_cfg=dyn_cfg,
            cam_distance=4.3,
            cam_elevation=-24.0,
            cam_azimuth=128.0,
            search_every=4,
        ),
        "low_beam": ScenarioSpec(
            id="low_beam",
            title="Overhead Low Beam (1.10 m)",
            subtitle="Height-aware crouching & upright recovery",
            duration_s=9.5,
            goal_xy=(8.0, 0.0),
            target_speed=1.00,
            static_boxes=beam_boxes,
            emm_cfg=beam_cfg,
            cam_distance=3.6,
            cam_elevation=-9.0,
            cam_azimuth=74.0,
        ),
    }


def load_supermimic_actor(actor_ckpt: Path, device: str) -> tuple[MultiEncoderAE, GenCoordRepresentation, np.ndarray, np.ndarray]:
    """Build exact SuperMimic proprio+history10 actor and extract G1 default_joint_pos & action_scale."""
    env_cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=True)
    robot_cfg = env_cfg.scene.entities["robot"]
    # Resolve default_joint_pos and action_scale in exact joint order
    def_jpos = np.zeros(29, dtype=np.float32)
    idx_l, _, val_l = resolve_matching_names_values(robot_cfg.init_state.joint_pos, JOINT_NAMES)
    for i, v in zip(idx_l, val_l):
        def_jpos[i] = float(v)

    act_cfg = env_cfg.actions["joint_pos"]
    act_scale = np.ones(29, dtype=np.float32)
    idx_s, _, val_s = resolve_matching_names_values(act_cfg.scale, JOINT_NAMES)
    for i, v in zip(idx_s, val_s):
        act_scale[i] = float(v)

    # Build GenCoordRepresentation & MultiEncoderAE matching training config
    rep = GenCoordRepresentation(29, torch.from_numpy(def_jpos).to(device))
    rep.actor_obs_mode = "proprio"
    rep.dt = 0.02

    runner_cfg = SuperMimicRunnerCfg(
        representation="gencoord",
        actor_obs="proprio",
        history_length=10,
    )
    num_goals = NUM_GOAL_FRAMES * (2 * 29 + 3 + 6)  # 670
    task_specs = resolve_task_specs(runner_cfg.tasks, rep, num_goals, device)
    obs_dim = rep.proprio_obs_dim(29)  # 93
    actor = MultiEncoderAE(
        obs_dim=obs_dim,
        action_dim=29,
        task_specs=task_specs,
        slot_mix=runner_cfg.slot_mix,
        latent_dim=runner_cfg.latent_dim,
        hidden_dims=runner_cfg.actor_hidden_dims,
        latent_bc_weight=runner_cfg.latent_bc_weight,
        history_length=runner_cfg.history_length,
    ).to(device)

    sd = torch.load(actor_ckpt, map_location=device, weights_only=True)
    actor.load_state_dict(sd, strict=True)
    actor.eval()
    return actor, rep, def_jpos, act_scale


def compile_scenario_model(spec: ScenarioSpec) -> tuple[mj.MjModel, dict[str, int]]:
    """Compile official mjlab G1 MjModel with real rigid-body obstacles injected via spec_fn."""
    env_cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=True)

    def inject_obstacles(mjspec: mj.MjSpec) -> None:
        wb = mjspec.worldbody
        # Upgrade visual quality (studio lighting, crisp floor grid, high offscreen resolution)
        mjspec.visual.global_.offwidth = 1280
        mjspec.visual.global_.offheight = 720
        mjspec.visual.quality.shadowsize = 2048

        # Static cylindrical pillars
        for idx, d in enumerate(spec.static_disks):
            g = wb.add_geom()
            g.name = d.name or f"obs_disk_{idx}"
            g.type = mj.mjtGeom.mjGEOM_CYLINDER
            h = 0.5 * (d.z_max - d.z_min)
            zc = 0.5 * (d.z_max + d.z_min)
            g.pos = [d.x, d.y, zc]
            g.size = [d.radius, h, 0.0]
            g.rgba = [0.90, 0.34, 0.16, 1.0]
            g.contype = 1
            g.conaffinity = 1
            # Add visual base ring (no collision, group 4 so LiDAR ignores visual-only markers)
            ring = wb.add_geom()
            ring.name = f"vis_ring_{idx}"
            ring.type = mj.mjtGeom.mjGEOM_CYLINDER
            ring.pos = [d.x, d.y, 0.004]
            ring.size = [d.radius + 0.06, 0.003, 0.0]
            ring.rgba = [0.95, 0.55, 0.25, 0.45]
            ring.group = 4
            ring.contype = 0
            ring.conaffinity = 0

        # Static boxes (corridor walls / overhead beam)
        for idx, b in enumerate(spec.static_boxes):
            g = wb.add_geom()
            g.name = b.name or f"obs_box_{idx}"
            g.type = mj.mjtGeom.mjGEOM_BOX
            cx = 0.5 * (b.xmin + b.xmax)
            cy = 0.5 * (b.ymin + b.ymax)
            cz = 0.5 * (b.z_min + b.z_max)
            hx = 0.5 * (b.xmax - b.xmin)
            hy = 0.5 * (b.ymax - b.ymin)
            hz = 0.5 * (b.z_max - b.z_min)
            g.pos = [cx, cy, cz]
            g.size = [hx, hy, hz]
            if b.is_ceiling:
                g.rgba = [0.95, 0.38, 0.14, 0.44]  # translucent amber-red ceiling beam
            elif "post" in (b.name or ""):
                g.rgba = [0.25, 0.28, 0.34, 1.0]
            else:
                g.rgba = [0.24, 0.52, 0.78, 0.45]  # translucent glass walls so robot stays clearly visible
            g.contype = 1
            g.conaffinity = 1

        # Dynamic moving obstacles (mocap rigid bodies)
        for md in spec.moving_disks:
            body = wb.add_body()
            body.name = md.name
            body.mocap = True
            p0 = md.pos_fn(0.0)
            body.pos = [p0[0], p0[1], md.z_center]
            g = body.add_geom()
            g.name = md.name
            g.type = mj.mjtGeom.mjGEOM_SPHERE
            g.size = [md.radius, 0.0, 0.0]
            g.rgba = list(md.rgba)
            g.contype = 1
            g.conaffinity = 1

        # Visual goal flag/beacon (no collision, group 4 so LiDAR ignores it)
        if spec.target_speed > 0.05:
            gb = wb.add_geom()
            gb.name = "vis_goal_pad"
            gb.type = mj.mjtGeom.mjGEOM_CYLINDER
            gb.pos = [spec.goal_xy[0], spec.goal_xy[1], 0.005]
            gb.size = [0.35, 0.004, 0.0]
            gb.rgba = [0.16, 0.82, 0.48, 0.75]
            gb.group = 4
            gb.contype = 0
            gb.conaffinity = 0

    orig_spec_fn = env_cfg.scene.spec_fn

    def combined_spec_fn(mjspec: mj.MjSpec) -> None:
        if orig_spec_fn is not None:
            orig_spec_fn(mjspec)
        inject_obstacles(mjspec)

    env_cfg.scene.spec_fn = combined_spec_fn
    scene = Scene(env_cfg.scene, device="cpu")
    model = scene.compile()
    # CRITICAL: apply exact mjlab MujocoCfg physics options (XML default timestep is 0.002, training uses 0.005!)
    model.opt.timestep = float(env_cfg.sim.mujoco.timestep)
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.iterations = int(env_cfg.sim.mujoco.iterations)
    model.opt.ls_iterations = int(env_cfg.sim.mujoco.ls_iterations)
    model.opt.impratio = float(env_cfg.sim.mujoco.impratio)

    mocap_map = {}
    for md in spec.moving_disks:
        bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, md.name)
        mocap_map[md.name] = int(model.body_mocapid[bid])
    return model, mocap_map


def add_ground_ellipse_to_scene(
    scn: mj.MjvScene,
    cx: float,
    cy: float,
    ux: float,
    uy: float,
    a: float,
    b: float,
    rgba: tuple[float, float, float, float],
    z: float = 0.012,
    n_seg: int = 20,
) -> None:
    """Draw a thin 3D capsule-ring ellipse on the ground inside MuJoCo mjvScene."""
    vx, vy = -uy, ux
    pts = []
    for i in range(n_seg + 1):
        th = 2.0 * math.pi * i / n_seg
        ca, sa = a * math.cos(th), b * math.sin(th)
        pts.append(np.array([cx + ca * ux + sa * vx, cy + ca * uy + sa * vy, z], dtype=np.float64))
    rgba_arr = np.array(rgba, dtype=np.float32)
    for i in range(n_seg):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mj.mjv_initGeom(
            g,
            mj.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).flatten(),
            rgba_arr,
        )
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.008, pts[i], pts[i + 1])
        scn.ngeom += 1


def add_lidar_overlay_to_scene(
    scn: mj.MjvScene,
    sensor_pos_w: np.ndarray,
    lidar_map: LidarLocalMap,
) -> None:
    """Draw head-mounted Livox Mid-360 sensor puck, subtle scan rays, and color-coded 3D hit points."""
    eye = np.eye(3, dtype=np.float64).flatten()

    def add_sphere(pos: np.ndarray, rad: float, rgba: np.ndarray) -> None:
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, np.array([rad, 0.0, 0.0]), pos.astype(np.float64), eye, rgba)
        scn.ngeom += 1

    def add_ray(p0: np.ndarray, p1: np.ndarray, rad: float, rgba: np.ndarray) -> None:
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), eye, rgba)
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, rad, p0.astype(np.float64), p1.astype(np.float64))
        scn.ngeom += 1

    # 1. Visual Livox Mid-360 puck on G1 head (zero physics impact)
    if scn.ngeom < scn.maxgeom:
        g = scn.geoms[scn.ngeom]
        mj.mjv_initGeom(
            g,
            mj.mjtGeom.mjGEOM_CYLINDER,
            np.array([0.034, 0.024, 0.0]),
            sensor_pos_w.astype(np.float64),
            eye,
            np.array([0.12, 0.85, 0.98, 0.92], dtype=np.float32),
        )
        scn.ngeom += 1

    def draw_cloud(pts: np.ndarray, max_n: int, rad: float, rgba_tuple: tuple[float, float, float, float]) -> np.ndarray:
        if len(pts) == 0:
            return pts
        # Keep points within 5.5m of sensor for clean visual focus
        d2 = np.sum((pts[:, :2] - sensor_pos_w[None, :2]) ** 2, axis=1)
        pts = pts[d2 < 5.5 * 5.5]
        if len(pts) == 0:
            return pts
        if len(pts) > max_n:
            idx = np.linspace(0, len(pts) - 1, max_n, dtype=np.int32)
            pts = pts[idx]
        rgba = np.array(rgba_tuple, dtype=np.float32)
        for p in pts:
            add_sphere(p, rad, rgba)
        return pts

    # 2. Color-coded 3D LiDAR point cloud
    draw_cloud(lidar_map.last_pts_ground, 70, 0.010, (0.38, 0.56, 0.72, 0.32))
    body_sub = draw_cloud(lidar_map.last_pts_body, 340, 0.017, (0.10, 0.90, 1.00, 0.92))
    ceil_sub = draw_cloud(lidar_map.last_pts_ceil, 220, 0.019, (1.00, 0.82, 0.14, 0.95))
    dyn_sub = draw_cloud(lidar_map.last_pts_dynamic, 130, 0.022, (1.00, 0.18, 0.42, 0.96))

    # 3. Sparse translucent laser scan rays from Mid-360 to active obstacle hits
    ray_rgba_cyan = np.array([0.15, 0.90, 1.00, 0.24], dtype=np.float32)
    ray_rgba_amber = np.array([1.00, 0.82, 0.18, 0.30], dtype=np.float32)
    ray_rgba_dyn = np.array([1.00, 0.22, 0.42, 0.38], dtype=np.float32)
    for arr, max_r, col in ((body_sub, 10, ray_rgba_cyan), (ceil_sub, 6, ray_rgba_amber), (dyn_sub, 6, ray_rgba_dyn)):
        if len(arr) > 0:
            ridx = np.linspace(0, len(arr) - 1, min(max_r, len(arr)), dtype=np.int32)
            for p in arr[ridx]:
                add_ray(sensor_pos_w, p, 0.0022, col)

    # 4. Velocity vectors on LiDAR-tracked moving obstacles
    vel_col = np.array([1.00, 0.20, 0.45, 0.92], dtype=np.float32)
    for tr in lidar_map.dynamic_obstacles:
        p0 = np.array([tr.x, tr.y, 0.5 * (tr.z_min + tr.z_max)], dtype=np.float64)
        p1 = np.array([tr.x + tr.vx * 0.8, tr.y + tr.vy * 0.8, p0[2]], dtype=np.float64)
        add_ray(p0, p1, 0.014, vel_col)


def draw_hud_panel(
    width: int,
    height: int,
    spec: ScenarioSpec,
    enable_env: bool,
    t_sim: float,
    char_xy: np.ndarray,
    char_yaw: float,
    traj_hist: list[tuple[float, float]],
    ellipses_w: np.ndarray,
    disks: list[DiskObstacle],
    boxes: list[BoxObstacle],
    z_max_robot: float,
    z_hist: list[float],
    search_ms: float,
    min_clear: float,
    coll_frames: int,
    fallen: bool,
    switches: int,
    lidar_map: LidarLocalMap | None = None,
    lidar_ms: float = 0.0,
) -> np.ndarray:
    """Render sleek dark telemetry sidebar (top: 2D top-down radar / live LiDAR ESDF, bottom: live metrics)."""
    panel = np.full((height, width, 3), (30, 23, 19), dtype=np.uint8)
    # Subtle left border
    panel[:, 0:2] = (72, 58, 48)
    is_lidar = lidar_map is not None

    # Header banner
    if not enable_env:
        mode_text = "Baseline MM + SuperMimic"
        accent = (90, 110, 240)
        sub_text = spec.title[:30]
    elif is_lidar:
        mode_text = "LiDAR EMM + SuperMimic"
        accent = (240, 210, 45)  # vivid cyan (BGR)
        short_titles = {
            "slalom": "Pillar Slalom",
            "corridor": "Corridor 1.12m",
            "dynamic_dodge": "Dynamic Dodge",
            "low_beam": "Low Beam 1.10m",
        }
        sub_text = f"Mid-360 10Hz | {short_titles.get(spec.id, spec.title[:16])}"
    else:
        mode_text = "EMM + SuperMimic (Oracle)"
        accent = (72, 218, 132)
        sub_text = spec.title[:30]
    cv2.rectangle(panel, (12, 12), (width - 12, 68), (44, 34, 28), -1)
    cv2.rectangle(panel, (12, 12), (18, 68), accent, -1)
    cv2.putText(panel, mode_text, (28, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (240, 245, 250), 2, cv2.LINE_AA)
    cv2.putText(panel, sub_text, (28, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (165, 175, 195), 1, cv2.LINE_AA)

    # 2D Top-Down Radar box
    rx0, ry0, rsize = 16, 82, width - 32
    rx1, ry1 = rx0 + rsize, ry0 + rsize
    cv2.rectangle(panel, (rx0, ry0), (rx1, ry1), (24, 18, 14), -1)
    cv2.rectangle(panel, (rx0, ry0), (rx1, ry1), (60, 68, 84), 1)
    radar_title = "LIVE LIDAR ESDF + PERCEPTION (1m)" if is_lidar else "TOP-DOWN ELLIPSE RADAR (1m grid)"
    cv2.putText(panel, radar_title, (rx0 + 8, ry0 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.37, (140, 155, 180), 1, cv2.LINE_AA)

    # Coordinate transform: center radar on robot (or slightly ahead)
    span = 2.6  # +/- 2.6m view
    center_x = float(char_xy[0]) + (0.6 if spec.target_speed > 0.1 else 0.0)
    center_y = float(char_xy[1]) * 0.5
    scale = (rsize - 24) / (2.0 * span)
    cx_px = rx0 + rsize // 2
    cy_px = ry0 + rsize // 2 + 8

    def w2p(wx: float, wy: float) -> tuple[int, int]:
        # World +X points UP in radar, World +Y points LEFT (natural forward-up view!)
        px = int(round(cx_px - (wy - center_y) * scale))
        py = int(round(cy_px - (wx - center_x) * scale))
        return px, py

    # Grid lines (every 1m)
    for gx in range(int(math.floor(center_x - span)), int(math.ceil(center_x + span)) + 1):
        p1, p2 = w2p(gx, center_y - span), w2p(gx, center_y + span)
        if ry0 + 22 <= p1[1] <= ry1 - 2:
            cv2.line(panel, (rx0 + 2, p1[1]), (rx1 - 2, p1[1]), (44, 34, 28), 1)
    for gy in range(int(math.floor(center_y - span)), int(math.ceil(center_y + span)) + 1):
        p1, p2 = w2p(center_x - span, gy), w2p(center_x + span, gy)
        if rx0 + 2 <= p1[0] <= rx1 - 2:
            cv2.line(panel, (p1[0], ry0 + 22), (p1[0], ry1 - 2), (44, 34, 28), 1)

    # Clip drawing inside radar box via ROI mask copy
    radar_img = panel[ry0 + 22 : ry1 - 1, rx0 + 1 : rx1 - 1].copy()
    ox, oy = rx0 + 1, ry0 + 22

    def w2r(wx: float, wy: float) -> tuple[int, int]:
        px, py = w2p(wx, wy)
        return px - ox, py - oy

    if is_lidar:
        # Pure robot-eye-view rendering from LiDAR local map (NO ground-truth obstacles!)
        rh_img, rw_img = radar_img.shape[:2]
        # 1. Draw online ESDF safety glow & occupied body cells
        py_grid, px_grid = np.mgrid[0:rh_img, 0:rw_img]
        wx_grid = center_x - (py_grid + oy - cy_px) / scale
        wy_grid = center_y - (px_grid + ox - cx_px) / scale
        esdf_vis = lidar_map.query_esdf_bilinear(wx_grid.astype(np.float32), wy_grid.astype(np.float32))
        z_in_vis, _ = lidar_map.query_ceiling(wx_grid.astype(np.float32), wy_grid.astype(np.float32))

        # Danger halo around static ESDF < barrier_threshold
        t_vis = max(spec.emm_cfg.barrier_threshold, 0.30)
        near_wall = (esdf_vis > 0.0) & (esdf_vis < t_vis)
        if np.any(near_wall):
            alpha = np.clip(1.0 - esdf_vis[near_wall] / t_vis, 0.0, 1.0)
            radar_img[near_wall, 0] = np.clip(radar_img[near_wall, 0] + alpha * 75, 0, 255).astype(np.uint8)
            radar_img[near_wall, 1] = np.clip(radar_img[near_wall, 1] + alpha * 60, 0, 255).astype(np.uint8)
            radar_img[near_wall, 2] = np.clip(radar_img[near_wall, 2] + alpha * 18, 0, 255).astype(np.uint8)
        # Solid static body occupancy (cyan)
        occ_px = esdf_vis <= 0.01
        radar_img[occ_px] = (210, 175, 40)
        # Overhead perceived ceiling footprint (amber tint)
        ceil_px = (z_in_vis < 1.50) & (~occ_px)
        if np.any(ceil_px):
            radar_img[ceil_px] = (
                (0.55 * radar_img[ceil_px] + 0.45 * np.array([35, 165, 240], dtype=np.float32)).astype(np.uint8)
            )
            c_min_z = float(np.min(z_in_vis[ceil_px]))
            cv2.putText(radar_img, f"LIDAR CEIL z={c_min_z:.2f}m", (6, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (60, 210, 255), 1, cv2.LINE_AA)

        # 2. Overlay current-scan raw LiDAR hits (crisp dots)
        for pts, col in ((lidar_map.last_pts_body, (255, 240, 110)), (lidar_map.last_pts_ceil, (50, 215, 255))):
            if len(pts) > 0:
                step_p = max(1, len(pts) // 260)
                for p in pts[::step_p]:
                    u, v = w2r(float(p[0]), float(p[1]))
                    if 0 <= u < rw_img and 0 <= v < rh_img:
                        radar_img[v, u] = col

        # 3. Overlay LiDAR-tracked dynamic clusters + estimated velocity arrows
        for tr in lidar_map.dynamic_obstacles:
            c_pt = w2r(tr.x, tr.y)
            rad_px = max(3, int(round(tr.radius * scale)))
            bar_px = max(4, int(round((tr.radius + spec.emm_cfg.barrier_threshold) * scale)))
            cv2.circle(radar_img, c_pt, bar_px, (95, 55, 165), 1, cv2.LINE_AA)
            cv2.circle(radar_img, c_pt, rad_px, (95, 45, 245), -1, cv2.LINE_AA)
            cv2.circle(radar_img, c_pt, rad_px, (180, 140, 255), 1, cv2.LINE_AA)
            tip = w2r(tr.x + tr.vx * 0.8, tr.y + tr.vy * 0.8)
            cv2.arrowedLine(radar_img, c_pt, tip, (140, 120, 255), 2, cv2.LINE_AA, tipLength=0.3)
    else:
        # Draw static/ceiling boxes (Oracle GT / Baseline mode)
        for b in boxes:
            p1 = w2r(b.xmax, b.ymax)
            p2 = w2r(b.xmin, b.ymin)
            if b.is_ceiling:
                cv2.rectangle(radar_img, p1, p2, (35, 145, 225), 2)
                cv2.putText(radar_img, f"BEAM z={b.z_min:.2f}m", (min(p1[0], p2[0]) + 4, min(p1[1], p2[1]) + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (60, 190, 245), 1, cv2.LINE_AA)
            else:
                cv2.rectangle(radar_img, p1, p2, (165, 115, 58), -1)
                cv2.rectangle(radar_img, p1, p2, (220, 165, 95), 1)

        # Draw disks + barrier rings
        for d in disks:
            c_pt = w2r(d.x, d.y)
            rad_px = max(2, int(round(d.radius * scale)))
            bar_px = max(3, int(round((d.radius + spec.emm_cfg.barrier_threshold) * scale)))
            cv2.circle(radar_img, c_pt, bar_px, (55, 55, 120), 1, cv2.LINE_AA)
            cv2.circle(radar_img, c_pt, rad_px, (45, 75, 235), -1, cv2.LINE_AA)
            cv2.circle(radar_img, c_pt, rad_px, (130, 165, 255), 1, cv2.LINE_AA)
            if math.hypot(d.vx, d.vy) > 0.05:
                tip = w2r(d.x + d.vx * 0.7, d.y + d.vy * 0.7)
                cv2.arrowedLine(radar_img, c_pt, tip, (90, 150, 255), 2, cv2.LINE_AA, tipLength=0.3)

    # Historical robot path
    if len(traj_hist) >= 2:
        pts = np.array([w2r(x, y) for x, y in traj_hist[-250:]], dtype=np.int32)
        cv2.polylines(radar_img, [pts], False, (220, 195, 70), 2, cv2.LINE_AA)

    # Desired straight direction arrow
    if spec.target_speed > 0.05:
        gx, gy = spec.goal_xy[0] - char_xy[0], spec.goal_xy[1] - char_xy[1]
        gn = max(math.hypot(gx, gy), 1e-6)
        p_now = w2r(char_xy[0], char_xy[1])
        p_des = w2r(char_xy[0] + 1.1 * gx / gn, char_xy[1] + 1.1 * gy / gn)
        cv2.arrowedLine(radar_img, p_now, p_des, (190, 165, 115), 2, cv2.LINE_AA, tipLength=0.25)

    # EMM predicted future ellipses
    colors = [(95, 235, 155), (65, 210, 130), (45, 170, 105), (30, 130, 82)]
    for k in range(len(ellipses_w)):
        ecx, ecy, eux, euy, ea, eb = ellipses_w[k, :6]
        if ea <= 0.01:
            continue
        evx, evy = -euy, eux
        epts = []
        for i in range(24):
            th = 2.0 * math.pi * i / 24
            wx = ecx + ea * math.cos(th) * eux + eb * math.sin(th) * evx
            wy = ecy + ea * math.cos(th) * euy + eb * math.sin(th) * evy
            epts.append(w2r(wx, wy))
        cv2.polylines(radar_img, [np.array(epts, dtype=np.int32)], True, colors[k % len(colors)], 2 if k < 2 else 1, cv2.LINE_AA)

    # Robot current position & heading arrow
    rp = w2r(char_xy[0], char_xy[1])
    rh = w2r(char_xy[0] + 0.42 * math.cos(char_yaw), char_xy[1] + 0.42 * math.sin(char_yaw))
    cv2.circle(radar_img, rp, 6, (250, 250, 255), -1, cv2.LINE_AA)
    cv2.arrowedLine(radar_img, rp, rh, (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)

    panel[ry0 + 22 : ry1 - 1, rx0 + 1 : rx1 - 1] = radar_img

    # Metrics Cards below radar
    y = ry1 + 16
    status_str = "FALLEN" if fallen else ("COLLISION!" if coll_frames > 0 and min_clear < 0.0 else "STABLE / SAFE")
    status_col = (70, 75, 245) if (fallen or coll_frames > 0) else (85, 225, 135)

    def row(label: str, val: str, col=(230, 236, 245)) -> None:
        nonlocal y
        cv2.putText(panel, label, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (145, 158, 178), 1, cv2.LINE_AA)
        cv2.putText(panel, val, (width - 155, y), cv2.FONT_HERSHEY_SIMPLEX, 0.49, col, 1, cv2.LINE_AA)
        y += 26

    row("Sim Time", f"{t_sim:5.2f} s")
    if is_lidar:
        row("Map + EMM", f"{lidar_ms + search_ms:5.2f} ms", (245, 215, 75))
        n_obs_pts = len(lidar_map.last_pts_body) + len(lidar_map.last_pts_ceil)
        n_dyn = len(lidar_map.dynamic_obstacles)
        row("LiDAR Obs/Dyn", f"{n_obs_pts:4d} / {n_dyn:d}", (235, 210, 90))
    else:
        row("EMM Search", f"{search_ms:5.2f} ms", (120, 235, 175))
    row("Min Clearance", (f"{min_clear:+5.2f} m" if min_clear < 50.0 else "  CLEAR"), (85, 225, 135) if min_clear > 0.05 else (70, 90, 245))
    row("Phys Collisions", f"{coll_frames:4d} frames", (85, 225, 135) if coll_frames == 0 else (70, 80, 245))
    row("Robot Height", f"{z_max_robot:5.2f} m")
    row("Status", status_str, status_col)

    # Mini height plot at bottom if ceiling scenario, else legend
    if any(b.is_ceiling for b in boxes):
        beam_z = next(b.z_min for b in boxes if b.is_ceiling)
        py0, py1 = y + 4, height - 14
        px0, px1 = 16, width - 16
        if py1 - py0 >= 40:
            cv2.rectangle(panel, (px0, py0), (px1, py1), (24, 18, 14), -1)
            cv2.rectangle(panel, (px0, py0), (px1, py1), (55, 65, 80), 1)
            cv2.putText(panel, f"HEAD HEIGHT vs BEAM ({beam_z:.2f}m)", (px0 + 6, py0 + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 165, 185), 1, cv2.LINE_AA)
            z_lo, z_hi = 0.80, 1.45
            by = int(py1 - 5 - (beam_z - z_lo) / (z_hi - z_lo) * (py1 - py0 - 20))
            cv2.line(panel, (px0 + 4, by), (px1 - 4, by), (40, 165, 245), 1)
            if len(z_hist) >= 2:
                hs = z_hist[-(px1 - px0 - 12):]
                pts = []
                for i, zv in enumerate(hs):
                    xx = px0 + 6 + int(i * (px1 - px0 - 12) / max(len(hs) - 1, 1))
                    yy = int(np.clip(py1 - 5 - (zv - z_lo) / (z_hi - z_lo) * (py1 - py0 - 20), py0 + 16, py1 - 4))
                    pts.append((xx, yy))
                cv2.polylines(panel, [np.array(pts, dtype=np.int32)], False, (95, 235, 155), 2, cv2.LINE_AA)
    else:
        ly = height - 66
        cv2.putText(panel, "LEGEND:", (18, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (140, 152, 170), 1, cv2.LINE_AA)
        if is_lidar:
            cv2.putText(panel, "Cyan: LiDAR ESDF  |  Amber: Overhead Ceil", (18, ly + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (165, 180, 200), 1, cv2.LINE_AA)
            cv2.putText(panel, "Magenta: Tracked Moving  |  Green: EMM", (18, ly + 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (165, 180, 200), 1, cv2.LINE_AA)
            cv2.putText(panel, "Mid-360 10Hz -> ESDF -> EMM -> SuperMimic", (18, ly + 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.33, (125, 138, 158), 1, cv2.LINE_AA)
        else:
            cv2.putText(panel, "Green: EMM Future Ellipses  |  Red: Obstacles", (18, ly + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (165, 180, 200), 1, cv2.LINE_AA)
            cv2.putText(panel, "Cyan: Robot Path  |  Blue Arrow: User Cmd", (18, ly + 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (165, 180, 200), 1, cv2.LINE_AA)
            cv2.putText(panel, "EMM 6.25Hz -> SuperMimic 50Hz -> MJ 200Hz", (18, ly + 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (125, 138, 158), 1, cv2.LINE_AA)

    return panel


def run_episode(
    scenario_id: str,
    actor_ckpt: Path,
    out_mp4: Path | None,
    enable_env: bool = True,
    device: str = "cpu",
    duration_override: float | None = None,
    render_fps: int = 30,
    perception: str = "gt",
    odom_pos_std: float = 0.0,
    odom_yaw_std: float = 0.0,
    no_render: bool = False,
) -> dict:
    """Run one closed-loop physical MuJoCo simulation and optionally render HD MP4."""
    scenarios = build_scenarios(enable_env=enable_env)
    spec = scenarios[scenario_id]
    if duration_override is not None:
        spec.duration_s = duration_override
    use_lidar = (perception == "lidar") and enable_env

    actor, rep, def_jpos, act_scale = load_supermimic_actor(actor_ckpt, device=device)
    model, mocap_map = compile_scenario_model(spec)
    data = mj.MjData(model)

    # Exact joint_idx -> ctrl_idx scatter map (CRITICAL: mjlab ctrl order != joint order!)
    joint_to_ctrl = np.zeros(29, dtype=np.int32)
    for ci in range(model.nu):
        jid = int(model.actuator_trnid[ci, 0]) - 1  # -1 skips floating_base_joint
        joint_to_ctrl[jid] = ci
    assert len(set(joint_to_ctrl.tolist())) == 29, "Invalid joint_to_ctrl mapping!"

    # Sensor & body IDs
    imu_ang_sid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SENSOR, "robot/imu_ang_vel")
    imu_ang_adr = int(model.sensor_adr[imu_ang_sid])
    lf_bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "robot/left_ankle_roll_link")
    rf_bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "robot/right_ankle_roll_link")
    pelvis_bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "robot/pelvis")
    torso_bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "robot/torso_link")
    lf_site_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "robot/left_foot")
    rf_site_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "robot/right_foot")
    # All robot body IDs for exact height, FK self-filter & collision tracking
    robot_bids = [
        i for i in range(1, model.nbody)
        if (mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, i) or "").startswith("robot/")
    ]
    obs_geom_ids = {
        i for i in range(model.ngeom)
        if (mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, i) or "").startswith("obs_")
    }
    robot_geom_ids = {
        i for i in range(model.ngeom)
        if model.geom_bodyid[i] in robot_bids and model.geom_contype[i] > 0
    }
    robot_geom_id_arr = np.array(sorted(robot_geom_ids), dtype=np.int32)
    robot_geom_rad = model.geom_rbound[robot_geom_id_arr].astype(np.float32)

    # Initialize EMM planner & robot state from clean standing frame
    planner = EMMPlanner(PACKED_DIR, EMM_DB_PATH, spec.emm_cfg)
    planner.reset(char_xy=np.array(spec.start_xy, dtype=np.float32), char_yaw=spec.start_yaw)
    j0, jv0, rp0, rq0 = planner.get_supermimic_goal_window()

    mj.mj_resetData(model, data)
    data.qpos[0:3] = rp0[0]
    data.qpos[3:7] = rq0[0]
    data.qpos[7:36] = j0[0]
    data.qvel[0:6] = 0.0
    data.qvel[6:35] = jv0[0]
    data.ctrl[joint_to_ctrl] = j0[0]
    for md in spec.moving_disks:
        p = md.pos_fn(0.0)
        data.mocap_pos[mocap_map[md.name]] = [p[0], p[1], md.z_center]
    mj.mj_forward(model, data)

    # Initialize simulated Livox Mid-360 LiDAR & online local ESDF/height map
    lidar_sensor: SimLivoxMid360 | None = None
    lidar_map: LidarLocalMap | None = None
    last_sensor_pos_w = np.zeros(3, dtype=np.float32)
    scan_every = 5  # 10 Hz @ 50 Hz control
    if use_lidar:
        lidar_cfg = LivoxMid360Config(odom_pos_std=odom_pos_std, odom_yaw_std=odom_yaw_std)
        lidar_sensor = SimLivoxMid360(model, torso_bid=torso_bid, cfg=lidar_cfg, seed=42)
        lidar_map = LidarLocalMap(LocalMapConfig())
        lidar_map.reset(np.array(spec.start_xy, dtype=np.float32))

    # Build initial proprio observation and fill 10-frame history
    def read_proprio(last_act: np.ndarray) -> np.ndarray:
        rquat = torch.from_numpy(data.qpos[3:7].astype(np.float32))[None, :]
        g_w = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32)
        proj_g = quat_apply_inverse(rquat, g_w)[0].numpy()
        imu_w = data.sensordata[imu_ang_adr : imu_ang_adr + 3].astype(np.float32)
        jpos_rel = (data.qpos[7:36] - def_jpos).astype(np.float32)
        jvel = data.qvel[6:35].astype(np.float32)
        return np.concatenate([proj_g, imu_w, jpos_rel, jvel, last_act.astype(np.float32)])

    last_action = np.zeros(29, dtype=np.float32)
    init_obs = read_proprio(last_action)
    history = np.repeat(init_obs[None, :], 10, axis=0)  # (10, 93), newest last

    # EGL Renderer (920 x 720 3D scene + 360 x 720 HUD = 1280 x 720)
    W_3D, H_3D, W_HUD = 920, 720, 360
    renderer = None
    proc = None
    cam = mj.MjvCamera()
    cam_lookat_smooth = np.array([data.qpos[0] + 0.4, data.qpos[1], 0.78], dtype=np.float64)
    if not no_render:
        assert out_mp4 is not None, "out_mp4 required unless no_render=True"
        renderer = mj.Renderer(model, height=H_3D, width=W_3D)
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        cam.distance = spec.cam_distance
        cam.elevation = spec.cam_elevation
        cam.azimuth = spec.cam_azimuth
        cam.lookat[:] = cam_lookat_smooth

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        ff_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W_3D + W_HUD}x{H_3D}", "-pix_fmt", "bgr24",
            "-r", str(render_fps), "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
            str(out_mp4),
        ]
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)

    # Simulation loop (50 Hz control, 200 Hz MuJoCo physics)
    decimation = 4
    ctrl_dt = 0.02
    n_steps = int(round(spec.duration_s / ctrl_dt))
    prev_lf = data.xpos[lf_bid].copy()
    prev_rf = data.xpos[rf_bid].copy()
    ground_z_est = 0.0

    traj_hist: list[tuple[float, float]] = []
    z_hist: list[float] = []
    search_ms_all: list[float] = []
    lidar_ms_all: list[float] = []
    coll_frames = 0
    min_clear_ep = 999.0
    fallen = False
    z_pre, z_under, z_post = [], [], []
    next_render_t = 0.0
    render_dt = 1.0 / render_fps

    for step in range(n_steps):
        t_sim = step * ctrl_dt

        # 1. Update dynamic obstacles in MuJoCo physics (external world truth for physics & evaluation ONLY)
        curr_disks = list(spec.static_disks)
        for md in spec.moving_disks:
            px, py = md.pos_fn(t_sim)
            vx, vy = md.vel_fn(t_sim)
            data.mocap_pos[mocap_map[md.name]] = [px, py, md.z_center]
            curr_disks.append(DiskObstacle(px, py, md.radius, vx, vy, md.z_center - md.radius, md.z_center + md.radius, md.name))
        if spec.moving_disks:
            mj.mj_kinematics(model, data)

        # 2. Read real physical robot state for DReCon closed-loop EMM sync
        char_xy = data.qpos[0:2].astype(np.float32)
        char_yaw = _yaw_from_quat_wxyz(data.qpos[3:7])
        lf_pos = data.xpos[lf_bid].astype(np.float32)
        rf_pos = data.xpos[rf_bid].astype(np.float32)
        lf_vel = ((lf_pos - prev_lf) / ctrl_dt).astype(np.float32) if step > 0 else np.zeros(3, dtype=np.float32)
        rf_vel = ((rf_pos - prev_rf) / ctrl_dt).astype(np.float32) if step > 0 else np.zeros(3, dtype=np.float32)
        prev_lf, prev_rf = lf_pos.copy(), rf_pos.copy()
        pelvis_vel = data.qvel[0:3].astype(np.float32)
        z_max_robot = float(max(data.xpos[b, 2] for b in robot_bids)) + 0.08
        traj_hist.append((float(char_xy[0]), float(char_xy[1])))
        z_hist.append(z_max_robot)

        if any(b.is_ceiling for b in spec.static_boxes):
            if char_xy[0] < 1.0:
                z_pre.append(z_max_robot)
            elif 1.5 <= char_xy[0] <= 3.0:
                z_under.append(z_max_robot)
            elif char_xy[0] > 3.5:
                z_post.append(z_max_robot)

        # 2b. Simulated Livox Mid-360 LiDAR scan & online perception update at 10 Hz
        if use_lidar and lidar_sensor is not None and lidar_map is not None and (step % scan_every == 0):
            # Estimate local floor height purely from robot's lowest foot sole site
            foot_z_min = float(min(data.site_xpos[lf_site_id, 2], data.site_xpos[rf_site_id, 2]))
            ground_z_est = 0.85 * ground_z_est + 0.15 * min(foot_z_min, 0.05) if step > 0 else min(foot_z_min, 0.05)
            pts_w, sensor_pos_w, _ = lidar_sensor.scan(data)
            last_sensor_pos_w = sensor_pos_w
            robot_geom_pos = data.geom_xpos[robot_geom_id_arr].astype(np.float32)
            lidar_map.update(
                pts_w=pts_w,
                sensor_pos_w=sensor_pos_w,
                robot_geom_pos=robot_geom_pos,
                robot_geom_rad=robot_geom_rad,
                char_xy=char_xy,
                ground_z=ground_z_est,
                z_head=z_max_robot,
                t_sim=t_sim,
            )
            lidar_ms_all.append(lidar_sensor.last_scan_ms + lidar_map.last_update_ms)

        # 3. EMM Search at 6.25 Hz (or immediately on step 0)
        if step % spec.search_every == 0 and not fallen:
            if use_lidar and lidar_map is not None:
                # ZERO-CHEAT: local steering + EMM environment penalties use ONLY lidar_map!
                tpos, tdir = lidar_map.steer_goal_target(char_xy, np.array(spec.goal_xy, dtype=np.float32), spec.target_speed)
                planner.search(
                    char_xy=char_xy,
                    char_yaw=char_yaw,
                    lf_pos_w=lf_pos,
                    rf_pos_w=rf_pos,
                    lf_vel_w=lf_vel,
                    rf_vel_w=rf_vel,
                    pelvis_vel_w=pelvis_vel,
                    target_pos_w=tpos,
                    target_dir_w=tdir,
                    target_speed=spec.target_speed,
                    disks=[],
                    boxes=[],
                    lidar_map=lidar_map,
                )
            else:
                tpos, tdir = make_goal_target(char_xy, np.array(spec.goal_xy, dtype=np.float32), spec.target_speed)
                planner.search(
                    char_xy=char_xy,
                    char_yaw=char_yaw,
                    lf_pos_w=lf_pos,
                    rf_pos_w=rf_pos,
                    lf_vel_w=lf_vel,
                    rf_vel_w=rf_vel,
                    pelvis_vel_w=pelvis_vel,
                    target_pos_w=tpos,
                    target_dir_w=tdir,
                    target_speed=spec.target_speed,
                    disks=curr_disks,
                    boxes=spec.static_boxes,
                )
            search_ms_all.append(planner.last_search_ms)

        # 4. Build SuperMimic goal_motion (640D) & history (1, 10, 93)
        jpos_w, jvel_w, tgt_rpos_w, tgt_rquat_w = planner.get_supermimic_goal_window(
            num_frames=NUM_GOAL_FRAMES, stride=GOAL_FRAME_STRIDE
        )
        content = np.concatenate([jpos_w, jvel_w], axis=-1).reshape(1, -1)  # (1, 580)
        rpos_t = torch.from_numpy(data.qpos[0:3].astype(np.float32))[None, :].to(device)
        rquat_t = torch.from_numpy(data.qpos[3:7].astype(np.float32))[None, :].to(device)
        tpos_t = torch.from_numpy(tgt_rpos_w)[None, :, :].to(device)
        tquat_t = torch.from_numpy(tgt_rquat_w)[None, :, :].to(device)
        _, rel_ori = assemble_anchor_window(rpos_t, rquat_t, tpos_t, tquat_t)
        goal_motion = torch.cat([torch.from_numpy(content).to(device), rel_ori], dim=-1)  # (1, 640)

        obs_now = read_proprio(last_action)
        history = np.roll(history, -1, axis=0)
        history[-1] = obs_now
        hist_t = torch.from_numpy(history)[None, :, :].to(device)

        with torch.inference_mode():
            td = build_actor_obs_td({"motion": goal_motion}, hist_t)
            act = actor(td)[0].cpu().numpy().astype(np.float32)

        last_action = act
        target_jpos = act * act_scale + def_jpos
        data.ctrl[joint_to_ctrl] = target_jpos

        # 5. Step MuJoCo rigid-body physics (4 substeps @ 200Hz) & check real contacts
        step_coll = False
        for sub in range(decimation):
            # Smoothly move dynamic mocap spheres at physics rate
            if spec.moving_disks:
                tsub = t_sim + (sub + 1) * (ctrl_dt / decimation)
                for md in spec.moving_disks:
                    px, py = md.pos_fn(tsub)
                    data.mocap_pos[mocap_map[md.name]] = [px, py, md.z_center]
            mj.mj_step(model, data)
            for ci in range(data.ncon):
                con = data.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                if (g1 in obs_geom_ids and g2 in robot_geom_ids) or (g2 in obs_geom_ids and g1 in robot_geom_ids):
                    step_coll = True

        if step_coll:
            coll_frames += 1

        # Compute instantaneous ground-truth clearance for objective benchmark evaluation
        cur_min = 999.0
        for d in curr_disks:
            cur_min = min(cur_min, math.hypot(char_xy[0] - d.x, char_xy[1] - d.y) - d.radius - 0.18)
        for b in spec.static_boxes:
            if b.is_ceiling:
                if b.xmin - 0.08 <= char_xy[0] <= b.xmax + 0.08 and b.ymin <= char_xy[1] <= b.ymax:
                    cur_min = min(cur_min, b.z_min - z_max_robot)
            elif "post" not in (b.name or ""):
                qx = min(max(char_xy[0], b.xmin), b.xmax)
                qy = min(max(char_xy[1], b.ymin), b.ymax)
                cur_min = min(cur_min, math.hypot(qx - char_xy[0], qy - char_xy[1]) - 0.18)
        min_clear_ep = min(min_clear_ep, cur_min)

        if data.xpos[pelvis_bid, 2] < 0.38:
            fallen = True

        planner.step_frame()

        # 6. Render HD frame at render_fps
        if (not no_render) and renderer is not None and proc is not None and (t_sim + 1e-6 >= next_render_t):
            next_render_t += render_dt
            # Smooth follow camera
            target_look = np.array([data.qpos[0] + 0.65, data.qpos[1] * 0.55, 0.78])
            cam_lookat_smooth = 0.90 * cam_lookat_smooth + 0.10 * target_look
            cam.lookat[:] = cam_lookat_smooth
            renderer.update_scene(data, camera=cam)

            # Overlay EMM 3D ground ellipses directly into MuJoCo scene
            ell_colors = [
                (0.18, 0.92, 0.52, 0.85),
                (0.14, 0.78, 0.45, 0.65),
                (0.10, 0.62, 0.38, 0.45),
                (0.08, 0.48, 0.32, 0.30),
            ]
            if enable_env:
                for k in range(len(planner.last_selected_ellipses_w)):
                    ecx, ecy, eux, euy, ea, eb = planner.last_selected_ellipses_w[k, :6]
                    if ea > 0.01:
                        add_ground_ellipse_to_scene(renderer.scene, ecx, ecy, eux, euy, ea, eb, ell_colors[k], z=0.012 + k * 0.002)

            # Overlay live 3D Livox Mid-360 point cloud & scan rays
            if use_lidar and lidar_map is not None:
                add_lidar_overlay_to_scene(renderer.scene, last_sensor_pos_w, lidar_map)

            rgb = renderer.render()
            bgr_3d = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            # Subtle top-left badge on 3D view
            if not enable_env:
                badge_col = (70, 85, 225)
                label_3d = "Baseline MM + SuperMimic (G1)"
            elif use_lidar:
                badge_col = (240, 210, 45)
                label_3d = "LiDAR EMM + SuperMimic (Mid-360)"
            else:
                badge_col = (55, 195, 115)
                label_3d = "Oracle EMM + SuperMimic (G1)"
            cv2.rectangle(bgr_3d, (16, 16), (405 if use_lidar else 355, 56), (18, 22, 28), -1)
            cv2.rectangle(bgr_3d, (16, 16), (22, 56), badge_col, -1)
            cv2.putText(bgr_3d, label_3d, (32, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (242, 246, 252), 2, cv2.LINE_AA)

            last_l_ms = (lidar_sensor.last_scan_ms + lidar_map.last_update_ms) if (use_lidar and lidar_sensor and lidar_map) else 0.0
            hud = draw_hud_panel(
                W_HUD, H_3D, spec, enable_env, t_sim, char_xy, char_yaw, traj_hist,
                planner.last_selected_ellipses_w, curr_disks, spec.static_boxes,
                z_max_robot, z_hist, planner.last_search_ms, cur_min, coll_frames, fallen, planner.switch_count,
                lidar_map=lidar_map if use_lidar else None,
                lidar_ms=last_l_ms,
            )
            frame = np.concatenate([bgr_3d, hud], axis=1)
            proc.stdin.write(frame.tobytes())

    if proc is not None:
        proc.stdin.close()
        proc.wait()
    if renderer is not None:
        renderer.close()

    metrics = {
        "scenario": scenario_id,
        "perception": "lidar" if use_lidar else ("gt" if enable_env else "baseline"),
        "enable_env": enable_env,
        "odom_noise": [odom_pos_std, odom_yaw_std] if use_lidar else None,
        "final_xy": [round(float(data.qpos[0]), 3), round(float(data.qpos[1]), 3)],
        "coll_frames": int(coll_frames),
        "min_clear_m": round(float(min_clear_ep), 3),
        "fallen": bool(fallen),
        "mean_search_ms": round(float(np.mean(search_ms_all)) if search_ms_all else 0.0, 2),
        "mean_lidar_ms": round(float(np.mean(lidar_ms_all)) if lidar_ms_all else 0.0, 2),
        "switches": int(planner.switch_count),
        "out_mp4": str(out_mp4) if out_mp4 is not None else None,
    }
    if z_under:
        metrics["z_pre"] = round(float(np.mean(z_pre)), 3) if z_pre else None
        metrics["z_under_mean"] = round(float(np.mean(z_under)), 3)
        metrics["z_under_min"] = round(float(np.min(z_under)), 3)
        metrics["z_post"] = round(float(np.mean(z_post)), 3) if z_post else None
    print("[RESULT]", json.dumps(metrics), flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--scenario", type=str, default="slalom", choices=["slalom", "corridor", "dynamic_dodge", "low_beam"])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--baseline", action="store_true", help="Disable environment features (Standard MM baseline)")
    parser.add_argument("--perception", type=str, default="gt", choices=["gt", "lidar"], help="Environment input source")
    parser.add_argument("--odom-pos-std", type=float, default=0.0, help="Optional FAST-LIO2 position jitter std (m)")
    parser.add_argument("--odom-yaw-std", type=float, default=0.0, help="Optional FAST-LIO2 yaw jitter std (rad)")
    parser.add_argument("--no-render", action="store_true", help="Headless physics evaluation without video rendering")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args()
    run_episode(
        scenario_id=args.scenario,
        actor_ckpt=args.actor,
        out_mp4=args.out,
        enable_env=not args.baseline,
        device=args.device,
        duration_override=args.duration,
        perception=args.perception,
        odom_pos_std=args.odom_pos_std,
        odom_yaw_std=args.odom_yaw_std,
        no_render=args.no_render,
    )


if __name__ == "__main__":
    main()

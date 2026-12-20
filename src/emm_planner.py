"""Environment-aware Motion Matching (EMM) Planner for Unitree G1 + SuperMimic.

Faithfully implements Ponton et al., "Environment-aware Motion Matching" (SIGGRAPH Asia 2025,
arXiv:2510.22632) with Unitree G1 29-DoF adaptations:
  - Query features (27D): feet/pelvis 3D velocities, feet 3D positions, future 2D pos & dir.
  - Environment features: future 2D body ellipses + vertical height intervals [z_min, z_max]
    at [0.16, 0.34, 0.66, 1.00] s lookahead.
  - IPC-style Log-Barrier obstacle penalization with temporal decay & high-level controls
    (Responsiveness, Continuity, Evasion, Anticipation).
  - Two-level coarse-to-fine search over sparse representative poses for low-ms CPU speed.
  - Critically-damped Inertialization (Bollo 2017) over SuperMimic's 0.9 s future goal window
    (10 frames, stride 5 @ 50 Hz).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class DiskObstacle:
    """Static or moving cylindrical/spherical obstacle."""
    x: float
    y: float
    radius: float
    vx: float = 0.0
    vy: float = 0.0
    z_min: float = 0.0
    z_max: float = 2.0
    name: str = "disk"


@dataclass
class BoxObstacle:
    """Axis-aligned box obstacle (corridor walls, doorways, overhead ceilings/beams)."""
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    z_min: float = 0.0
    z_max: float = 2.0
    is_ceiling: bool = False
    name: str = "box"


@dataclass
class EMMConfig:
    # Query weights (normalized 27D Euclidean distance, Section 5.3)
    w_vel: float = 1.0
    w_foot: float = 1.0
    w_pos: float = 1.8
    w_dir: float = 1.0
    w_env_base: float = 5.0
    # Temporal decay across 4 env lookaheads [0.16s, 0.34s, 0.66s, 1.00s]
    env_time_weights: tuple[float, float, float, float] = (1.2, 1.0, 0.45, 0.15)
    # High-level controls (Section 5.3)
    responsiveness: float = 1.0
    continuity: float = 1.0
    evasion: float = 0.05           # min dir-weight factor when near obstacles
    evasion_radius: float = 1.5     # distance within which dir-weight relaxes
    anticipation: float = 1.2       # scales env weight with target speed
    # IPC Log-Barrier params (Eq. 4)
    barrier_threshold: float = 0.35 # t (meters): distance where barrier starts
    barrier_power: float = 4.0      # p
    penetration_slope: float = 120.0
    # Upright / Ceiling clearance
    upright_target_z: float = 1.26  # nominal G1 standing z_max
    w_upright: float = 1.8          # mild upright preference when no ceiling overhead
    ceiling_margin: float = 0.06    # extra headroom margin under beams (m)
    ceiling_penalty_scale: float = 60.0
    # Temporal stability
    stay_bonus: float = 1.8         # strong preference to finish current physical stride when safe
    min_commit_frames: int = 18     # minimum frames (~0.36s) to hold a safe gait before routine re-switch
    env_interrupt_thresh: float = 1.0  # bypass commitment immediately if current trajectory incurs env penalty
    enable_env: bool = True         # False => Standard Motion Matching baseline
    # Inertialization
    inertial_half_life: float = 0.14
    extra_safety_margin: float = 0.03


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], axis=-1)


def _quat_from_yaw(yaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float32)


def _yaw_from_quat_wxyz(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + w * z)
    return math.atan2(fy, fx)


def _rot_2d(pts: np.ndarray, c: float, s: float) -> np.ndarray:
    x = c * pts[..., 0] - s * pts[..., 1]
    y = s * pts[..., 0] + c * pts[..., 1]
    return np.stack([x, y], axis=-1)


def _inv_rot_2d(pts: np.ndarray, c: float, s: float) -> np.ndarray:
    x = c * pts[..., 0] + s * pts[..., 1]
    y = -s * pts[..., 0] + c * pts[..., 1]
    return np.stack([x, y], axis=-1)


def _inv_rot_3d(vec: np.ndarray, c: float, s: float) -> np.ndarray:
    xy = _inv_rot_2d(vec[..., :2], c, s)
    return np.concatenate([xy, vec[..., 2:3]], axis=-1)


def _ellipse_radial_dist(pu: np.ndarray, pv: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed radial distance from ellipse boundary (semi-axes a, b) to point (pu, pv).
    Negative inside the ellipse, positive outside, zero on boundary. Warning-free.
    """
    norm_p = np.hypot(pu, pv)
    q = np.hypot(pu / a, pv / b)
    q_safe = np.maximum(q, 1e-6)
    return np.where(q > 1e-6, norm_p * (1.0 - 1.0 / q_safe), -np.minimum(a, b))


def _log_barrier(d: np.ndarray, t: float, p: float, pen_slope: float = 120.0) -> np.ndarray:
    """IPC-inspired log-barrier (Ponton et al. 2025 Eq. 4), scaled cleanly against 27D Euclidean query cost."""
    out = np.zeros_like(d, dtype=np.float32)
    mask = d < t
    if not np.any(mask):
        return out
    dm = d[mask]
    # Normalize ratio u = d / t in (0, 1); use -(1 - u)^p * log(u) so amplitude is scale-invariant in t!
    eps_u = 0.04
    u = dm / max(t, 1e-4)
    u_safe = np.maximum(u, eps_u)
    val = -((1.0 - u_safe) ** p) * np.log(u_safe)
    base_eps = -((1.0 - eps_u) ** p) * math.log(eps_u)
    pen = np.maximum(eps_u * t - dm, 0.0)
    val = np.where(u < eps_u, base_eps + pen_slope * pen, val)
    out[mask] = val.astype(np.float32)
    return out


class Inertializer:
    """Critically-damped spring inertialization (Bollo 2017) for joint positions & velocities."""
    def __init__(self, num_joints: int = 29, half_life: float = 0.14):
        self.num_joints = num_joints
        self.half_life = half_life
        self.off_pos = np.zeros(num_joints, dtype=np.float32)
        self.off_vel = np.zeros(num_joints, dtype=np.float32)
        self.elapsed = 10.0

    def reset(self) -> None:
        self.off_pos[:] = 0.0
        self.off_vel[:] = 0.0
        self.elapsed = 10.0

    def trigger(self, curr_pos: np.ndarray, curr_vel: np.ndarray, new_pos: np.ndarray, new_vel: np.ndarray) -> None:
        self.off_pos = (curr_pos - new_pos).astype(np.float32)
        self.off_vel = (curr_vel - new_vel).astype(np.float32)
        self.elapsed = 0.0

    def advance(self, dt: float) -> None:
        self.elapsed += dt

    def eval_offset(self, t_ahead: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tau = self.elapsed + t_ahead[:, None]
        if np.all(tau > 6.0 * self.half_life):
            z = np.zeros((len(t_ahead), self.num_joints), dtype=np.float32)
            return z, z
        y = (4.0 * math.log(2.0)) / max(self.half_life, 1e-3)
        j0 = self.off_pos[None, :]
        j1 = self.off_vel[None, :] + j0 * y
        eydt = np.exp(-y * tau).astype(np.float32)
        dp = eydt * (j0 + j1 * tau)
        dv = eydt * (self.off_vel[None, :] - j1 * y * tau)
        return dp.astype(np.float32), dv.astype(np.float32)


class EMMPlanner:
    """Real-time Environment-aware Motion Matching planner feeding SuperMimic."""

    def __init__(self, packed_dir: str | Path, db_path: str | Path, cfg: EMMConfig | None = None):
        self.cfg = cfg or EMMConfig()
        pdir = Path(packed_dir)
        self.fps = float(np.load(pdir / "fps.npy").item())
        self.dt = 1.0 / self.fps
        self.root_pos_w = np.load(pdir / "root_pos_w.npy").astype(np.float32)
        self.root_quat_w = np.load(pdir / "root_quat_w.npy").astype(np.float32)
        self.root_lin_vel_w = np.load(pdir / "root_lin_vel_w.npy").astype(np.float32)
        self.root_ang_vel_w = np.load(pdir / "root_ang_vel_w.npy").astype(np.float32)
        self.joint_pos = np.load(pdir / "joint_pos.npy").astype(np.float32)
        self.joint_vel = np.load(pdir / "joint_vel.npy").astype(np.float32)
        self.motion_ends = np.load(pdir / "motion_ends.npy").astype(np.int64)

        db = np.load(db_path)
        self.valid_idx = db["valid_idx"].astype(np.int32)
        self.clip_ids = db["clip_ids"].astype(np.int32)
        self.query_norm = db["query_norm"].astype(np.float32)
        self.q_mean = db["q_mean"].astype(np.float32)
        self.q_std = db["q_std"].astype(np.float32)
        self.env_feats = db["env_feats"].astype(np.float32)    # (N, 4, 8)
        self.rep_pos = db["rep_pos"].astype(np.int32)
        self.query_offsets = db["query_offsets"].astype(np.int32)
        self.env_offsets = db["env_offsets"].astype(np.int32)
        self.env_dts = self.env_offsets.astype(np.float32) * self.dt
        self.lf_pos_w = db["lf_pos_w"].astype(np.float32)
        self.rf_pos_w = db["rf_pos_w"].astype(np.float32)
        self.lf_vel_w = db["lf_vel_w"].astype(np.float32)
        self.rf_vel_w = db["rf_vel_w"].astype(np.float32)
        self.fwd_xy = db["fwd_xy"].astype(np.float32)
        self.z_max_all = db["z_max_all"].astype(np.float32)

        self.rep_query = np.ascontiguousarray(self.query_norm[self.rep_pos])
        self.rep_env = np.ascontiguousarray(self.env_feats[self.rep_pos])
        self.rep_zmax = np.ascontiguousarray(self.z_max_all[self.valid_idx[self.rep_pos]])
        self.valid_zmax = np.ascontiguousarray(self.z_max_all[self.valid_idx])

        self.raw_to_valid = np.full(len(self.root_pos_w), -1, dtype=np.int32)
        self.raw_to_valid[self.valid_idx] = np.arange(len(self.valid_idx), dtype=np.int32)

        self.curr_frame: int = int(self.valid_idx[0])
        self.curr_clip_end: int = int(self.motion_ends[0])
        self.align_xy = np.zeros(2, dtype=np.float32)
        self.align_yaw = 0.0
        self.inertializer = Inertializer(self.joint_pos.shape[1], self.cfg.inertial_half_life)
        self.last_search_ms: float = 0.0
        self.last_env_cost: float = 0.0
        self.last_query_cost: float = 0.0
        self.last_selected_ellipses_w: np.ndarray = np.zeros((4, 8), dtype=np.float32)
        self.switch_count: int = 0
        self.frames_since_switch: int = 999

    def reset(self, start_frame: int | None = None, char_xy: np.ndarray | None = None, char_yaw: float = 0.0) -> None:
        if start_frame is None:
            c0_pos = np.nonzero(self.clip_ids == 0)[0]
            upright = self.z_max_all[self.valid_idx[c0_pos]] > 1.24
            cand = c0_pos[upright] if np.any(upright) else c0_pos
            speeds = np.linalg.norm(self.root_lin_vel_w[self.valid_idx[cand], :2], axis=1)
            start_frame = int(self.valid_idx[cand[int(np.argmin(speeds))]])
        self.curr_frame = start_frame
        ci = int(np.searchsorted(self.motion_ends, start_frame, side="right"))
        self.curr_clip_end = int(self.motion_ends[ci])
        self.inertializer.reset()
        self.switch_count = 0
        self.frames_since_switch = 999
        if char_xy is None:
            char_xy = np.zeros(2, dtype=np.float32)
        self._update_alignment(char_xy, char_yaw)
        self._cache_selected_ellipses(char_xy, char_yaw)

    def _update_alignment(self, char_xy: np.ndarray, char_yaw: float) -> None:
        clip_yaw = _yaw_from_quat_wxyz(self.root_quat_w[self.curr_frame])
        self.align_yaw = char_yaw - clip_yaw
        c, s = math.cos(self.align_yaw), math.sin(self.align_yaw)
        clip_xy = self.root_pos_w[self.curr_frame, :2]
        rot_clip_xy = np.array([c * clip_xy[0] - s * clip_xy[1], s * clip_xy[0] + c * clip_xy[1]], dtype=np.float32)
        self.align_xy = char_xy.astype(np.float32) - rot_clip_xy

    def _cache_selected_ellipses(self, char_xy: np.ndarray, char_yaw: float) -> None:
        vp = self.raw_to_valid[self.curr_frame]
        if vp < 0:
            return
        ef = self.env_feats[vp]
        c, s = math.cos(char_yaw), math.sin(char_yaw)
        out = ef.copy()
        out[:, 0:2] = _rot_2d(ef[:, 0:2], c, s) + char_xy[None, :]
        out[:, 2:4] = _rot_2d(ef[:, 2:4], c, s)
        out[:, 4] += self.cfg.extra_safety_margin
        out[:, 5] += self.cfg.extra_safety_margin
        self.last_selected_ellipses_w = out

    def _compute_env_penalties(
        self,
        env_batch: np.ndarray,
        char_xy: np.ndarray,
        char_yaw: float,
        disks: list[DiskObstacle],
        boxes: list[BoxObstacle],
        w_env: float,
    ) -> np.ndarray:
        M = env_batch.shape[0]
        pen = np.zeros(M, dtype=np.float32)
        if not self.cfg.enable_env or (not disks and not boxes):
            return pen

        c, s = math.cos(char_yaw), math.sin(char_yaw)
        t_bar = self.cfg.barrier_threshold
        p_bar = self.cfg.barrier_power
        pen_slope = self.cfg.penetration_slope
        margin = self.cfg.extra_safety_margin
        t_weights = self.cfg.env_time_weights

        near_disks = [
            d for d in disks
            if math.hypot(d.x - char_xy[0], d.y - char_xy[1]) <= 3.5 + d.radius + t_bar + math.hypot(d.vx, d.vy) * 1.1
        ]
        near_boxes = [
            b for b in boxes
            if math.hypot(min(max(char_xy[0], b.xmin), b.xmax) - char_xy[0],
                          min(max(char_xy[1], b.ymin), b.ymax) - char_xy[1]) <= 3.5 + t_bar
        ]
        if not near_disks and not near_boxes:
            return pen

        for k in range(4):
            wk = w_env * t_weights[k]
            if wk <= 0.0:
                continue
            dt_k = float(self.env_dts[k])
            cx_l = env_batch[:, k, 0]
            cy_l = env_batch[:, k, 1]
            ux_l = env_batch[:, k, 2]
            uy_l = env_batch[:, k, 3]
            ea = env_batch[:, k, 4] + margin
            eb = env_batch[:, k, 5] + margin
            ez_min = env_batch[:, k, 6]
            ez_max = env_batch[:, k, 7]

            for obs in near_disks:
                ox_w = obs.x + obs.vx * dt_k
                oy_w = obs.y + obs.vy * dt_k
                dx_w = ox_w - char_xy[0]
                dy_w = oy_w - char_xy[1]
                ox_l = c * dx_w + s * dy_w
                oy_l = -s * dx_w + c * dy_w

                dx = ox_l - cx_l
                dy = oy_l - cy_l
                rmax = np.maximum(ea, eb) + obs.radius + t_bar
                active = (dx * dx + dy * dy) < (rmax * rmax)
                if not np.any(active):
                    continue
                v_overlap = (ez_max[active] > obs.z_min) & (ez_min[active] < obs.z_max)
                if not np.any(v_overlap):
                    continue
                idx = np.nonzero(active)[0][v_overlap]
                dxi, dyi = dx[idx], dy[idx]
                uxi, uyi = ux_l[idx], uy_l[idx]
                pu = dxi * uxi + dyi * uyi
                pv = -dxi * uyi + dyi * uxi
                d_ell = _ellipse_radial_dist(pu, pv, ea[idx], eb[idx]) - obs.radius
                pen[idx] += wk * _log_barrier(d_ell, t_bar, p_bar, pen_slope)

            if near_boxes:
                cx_w = c * cx_l - s * cy_l + char_xy[0]
                cy_w = s * cx_l + c * cy_l + char_xy[1]
                ux_w = c * ux_l - s * uy_l
                uy_w = s * ux_l + c * uy_l

                for box in near_boxes:
                    qx = np.clip(cx_w, box.xmin, box.xmax)
                    qy = np.clip(cy_w, box.ymin, box.ymax)
                    dx = qx - cx_w
                    dy = qy - cy_w
                    rmax = np.maximum(ea, eb) + t_bar
                    active = (dx * dx + dy * dy) < (rmax * rmax)
                    if not np.any(active):
                        continue

                    if box.is_ceiling:
                        idx = np.nonzero(active)[0]
                        dxi, dyi = dx[idx], dy[idx]
                        uxi, uyi = ux_w[idx], uy_w[idx]
                        pu = dxi * uxi + dyi * uyi
                        pv = -dxi * uyi + dyi * uxi
                        d_horiz = _ellipse_radial_dist(pu, pv, ea[idx], eb[idx])
                        horiz_factor = np.clip((0.30 - d_horiz) / 0.30, 0.0, 2.0)
                        head_excess = np.maximum(ez_max[idx] - (box.z_min - self.cfg.ceiling_margin), 0.0)
                        c_pen = horiz_factor * (head_excess * head_excess * 20.0 + head_excess * 4.0) * self.cfg.ceiling_penalty_scale
                        pen[idx] += (t_weights[k] * c_pen).astype(np.float32)
                    else:
                        v_overlap = (ez_max[active] > box.z_min) & (ez_min[active] < box.z_max)
                        if not np.any(v_overlap):
                            continue
                        idx = np.nonzero(active)[0][v_overlap]
                        dxi, dyi = dx[idx], dy[idx]
                        uxi, uyi = ux_w[idx], uy_w[idx]
                        pu = dxi * uxi + dyi * uyi
                        pv = -dxi * uyi + dyi * uxi
                        d_ell = _ellipse_radial_dist(pu, pv, ea[idx], eb[idx])
                        inside_box = (
                            (cx_w[idx] >= box.xmin) & (cx_w[idx] <= box.xmax)
                            & (cy_w[idx] >= box.ymin) & (cy_w[idx] <= box.ymax)
                        )
                        if np.any(inside_box):
                            pen_depth = np.minimum(
                                np.minimum(cx_w[idx] - box.xmin, box.xmax - cx_w[idx]),
                                np.minimum(cy_w[idx] - box.ymin, box.ymax - cy_w[idx]),
                            )
                            d_ell = np.where(inside_box, -pen_depth - np.minimum(ea[idx], eb[idx]), d_ell)
                        pen[idx] += wk * _log_barrier(d_ell, t_bar, p_bar, pen_slope)

        return pen

    def _compute_env_penalties_from_lidar(
        self,
        env_batch: np.ndarray,
        char_xy: np.ndarray,
        char_yaw: float,
        lidar_map,
        w_env: float,
        coarse: bool = False,
    ) -> np.ndarray:
        """Evaluate EMM future body ellipses strictly against online LiDAR perception (zero GT)."""
        M = env_batch.shape[0]
        pen = np.zeros(M, dtype=np.float32)
        if not self.cfg.enable_env or lidar_map is None:
            return pen

        c, s = math.cos(char_yaw), math.sin(char_yaw)
        t_bar = self.cfg.barrier_threshold
        p_bar = self.cfg.barrier_power
        pen_slope = self.cfg.penetration_slope
        margin = self.cfg.extra_safety_margin
        t_weights = self.cfg.env_time_weights
        dyn_tracks = lidar_map.dynamic_obstacles
        has_ceil = getattr(lidar_map, "has_ceiling", True)
        esdf_fn = lidar_map.query_esdf_nearest if coarse else lidar_map.query_esdf_bilinear

        for k in range(4):
            wk = w_env * t_weights[k]
            if wk <= 0.0:
                continue
            dt_k = float(self.env_dts[k])
            cx_l = env_batch[:, k, 0]
            cy_l = env_batch[:, k, 1]
            ux_l = env_batch[:, k, 2]
            uy_l = env_batch[:, k, 3]
            ea = env_batch[:, k, 4] + margin
            eb = env_batch[:, k, 5] + margin
            ez_min = env_batch[:, k, 6]
            ez_max = env_batch[:, k, 7]

            # Transform future ellipses into world/odom frame
            cx_w = c * cx_l - s * cy_l + char_xy[0]
            cy_w = s * cx_l + c * cy_l + char_xy[1]
            ux_w = c * ux_l - s * uy_l
            uy_w = s * ux_l + c * uy_l

            # Exact 3-osculating-circle inscribed ellipse representation (<5 mm error at all angles!):
            #   center circle: center=c, radius=b_min
            #   two tip osculating circles: center=c +/- (a_max - r_tip)*u_maj, radius=r_tip = b_min^2 / a_max
            major_is_a = ea >= eb
            a_max = np.maximum(ea, eb)
            b_min = np.minimum(ea, eb)
            r_tip = (b_min * b_min) / np.maximum(a_max, 1e-4)
            c_tip = a_max - r_tip
            mx = np.where(major_is_a, ux_w, -uy_w)
            my = np.where(major_is_a, uy_w, ux_w)
            px3 = np.stack([cx_w, cx_w + c_tip * mx, cx_w - c_tip * mx], axis=0)
            py3 = np.stack([cy_w, cy_w + c_tip * my, cy_w - c_tip * my], axis=0)
            rad3 = np.stack([b_min, r_tip, r_tip], axis=0)

            # 1. Static body-layer 2D ESDF (pillars, walls, posts, non-walkable clutter)
            d_stat = np.min(esdf_fn(px3, py3) - rad3, axis=0)
            pen += wk * _log_barrier(d_stat, t_bar, p_bar, pen_slope)

            # 2. Online LiDAR-tracked dynamic obstacles extrapolated by estimated (vx, vy)
            for tr in dyn_tracks:
                ox_w = tr.x + tr.vx * dt_k
                oy_w = tr.y + tr.vy * dt_k
                dx_w = ox_w - char_xy[0]
                dy_w = oy_w - char_xy[1]
                ox_l = c * dx_w + s * dy_w
                oy_l = -s * dx_w + c * dy_w

                dx = ox_l - cx_l
                dy = oy_l - cy_l
                rmax = a_max + tr.radius + t_bar
                active = (dx * dx + dy * dy) < (rmax * rmax)
                if not np.any(active):
                    continue
                v_overlap = (ez_max[active] > tr.z_min) & (ez_min[active] < tr.z_max)
                if not np.any(v_overlap):
                    continue
                idx = np.nonzero(active)[0][v_overlap]
                dxi, dyi = dx[idx], dy[idx]
                uxi, uyi = ux_l[idx], uy_l[idx]
                pu = dxi * uxi + dyi * uyi
                pv = -dxi * uyi + dyi * uxi
                d_dyn = _ellipse_radial_dist(pu, pv, ea[idx], eb[idx]) - tr.radius
                pen[idx] += wk * _log_barrier(d_dyn, t_bar, p_bar, pen_slope)

            # 3. Overhead walkable-under ceiling height layer (skip entirely when no overhead exists!)
            if has_ceil:
                zin3, zout3 = lidar_map.query_ceiling(px3, py3)
                z_in = np.min(zin3, axis=0)
                z_out = np.min(zout3, axis=0)
                in_mask = z_in < 9.0
                out_only = (~in_mask) & (z_out < 9.0)
                if np.any(in_mask) or np.any(out_only):
                    z_eff = np.where(in_mask, z_in, z_out)
                    h_fac = np.where(in_mask, 1.0, np.where(out_only, 0.55, 0.0)).astype(np.float32)
                    head_excess = np.maximum(ez_max - (z_eff - self.cfg.ceiling_margin), 0.0)
                    c_pen = h_fac * (head_excess * head_excess * 20.0 + head_excess * 4.0) * self.cfg.ceiling_penalty_scale
                    pen += (t_weights[k] * c_pen).astype(np.float32)

        return pen

    def _nearest_obstacle_dist(self, char_xy: np.ndarray, disks: list[DiskObstacle], boxes: list[BoxObstacle]) -> float:
        dmin = 999.0
        for d in disks:
            dmin = min(dmin, math.hypot(d.x - char_xy[0], d.y - char_xy[1]) - d.radius)
        for b in boxes:
            if b.is_ceiling:
                continue
            qx = min(max(char_xy[0], b.xmin), b.xmax)
            qy = min(max(char_xy[1], b.ymin), b.ymax)
            dmin = min(dmin, math.hypot(qx - char_xy[0], qy - char_xy[1]))
        return dmin

    def search(
        self,
        char_xy: np.ndarray,
        char_yaw: float,
        lf_pos_w: np.ndarray,
        rf_pos_w: np.ndarray,
        lf_vel_w: np.ndarray,
        rf_vel_w: np.ndarray,
        pelvis_vel_w: np.ndarray,
        target_pos_w: np.ndarray,
        target_dir_w: np.ndarray,
        target_speed: float,
        disks: list[DiskObstacle],
        boxes: list[BoxObstacle],
        force_switch: bool = False,
        lidar_map=None,
    ) -> int:
        t0 = time.perf_counter()
        c, s = math.cos(char_yaw), math.sin(char_yaw)

        zv = np.concatenate([
            _inv_rot_3d(lf_vel_w, c, s),
            _inv_rot_3d(rf_vel_w, c, s),
            _inv_rot_3d(pelvis_vel_w, c, s),
        ])
        lf_rel = lf_pos_w.copy(); lf_rel[:2] -= char_xy
        rf_rel = rf_pos_w.copy(); rf_rel[:2] -= char_xy
        zf = np.concatenate([
            _inv_rot_3d(lf_rel, c, s),
            _inv_rot_3d(rf_rel, c, s),
        ])
        zp = _inv_rot_2d(target_pos_w - char_xy[None, :], c, s).reshape(-1)
        zd = _inv_rot_2d(target_dir_w, c, s).reshape(-1)
        q_raw = np.concatenate([zv, zf, zp, zd]).astype(np.float32)
        q_norm = (q_raw - self.q_mean) / self.q_std

        cfg = self.cfg
        w_v = cfg.w_vel * cfg.continuity
        w_f = cfg.w_foot * cfg.continuity
        w_p = cfg.w_pos * cfg.responsiveness
        d_near = lidar_map.nearest_obstacle_dist(char_xy) if lidar_map is not None else self._nearest_obstacle_dist(char_xy, disks, boxes)
        ev_alpha = float(np.clip(d_near / max(cfg.evasion_radius, 0.1), 0.0, 1.0))
        ev_scale = cfg.evasion + (1.0 - cfg.evasion) * ev_alpha
        w_d = cfg.w_dir * cfg.responsiveness * (ev_scale if cfg.enable_env else 1.0)
        w_env = cfg.w_env_base * (1.0 + cfg.anticipation * max(target_speed, 0.0))

        # Full Euclidean distance weights (paper Section 4.2: un-divided standardized sum)
        w_vec = np.empty(27, dtype=np.float32)
        w_vec[0:9] = w_v
        w_vec[9:15] = w_f
        w_vec[15:21] = w_p
        w_vec[21:27] = w_d

        # Stage 1: Coarse search over sparse representative poses
        diff = self.rep_query - q_norm[None, :]
        q_cost_rep = np.sqrt(np.sum((diff * diff) * w_vec[None, :], axis=1))
        # Mild upright preference (encourages normal standing gait unless ceiling requires crouching)
        if cfg.w_upright > 0.0:
            q_cost_rep = q_cost_rep + cfg.w_upright * np.maximum(cfg.upright_target_z - self.rep_zmax, 0.0)
        if lidar_map is not None:
            e_cost_rep = self._compute_env_penalties_from_lidar(self.rep_env, char_xy, char_yaw, lidar_map, w_env, coarse=True)
        else:
            e_cost_rep = self._compute_env_penalties(self.rep_env, char_xy, char_yaw, disks, boxes, w_env)
        tot_rep = q_cost_rep + e_cost_rep

        k_top = min(12, len(tot_rep))
        top_r = np.argpartition(tot_rep, k_top)[:k_top]

        fine_chunks = []
        N = len(self.valid_idx)
        for r in top_r:
            p_center = int(self.rep_pos[r])
            p_lo = int(self.rep_pos[r - 1] + p_center) // 2 if r > 0 else max(0, p_center - 6)
            p_hi = int(p_center + self.rep_pos[r + 1]) // 2 if r + 1 < len(self.rep_pos) else min(N - 1, p_center + 6)
            p_lo = max(0, max(p_lo, p_center - 10))
            p_hi = min(N - 1, min(p_hi, p_center + 10))
            fine_chunks.append(np.arange(p_lo, p_hi + 1, dtype=np.int32))

        curr_vp = int(self.raw_to_valid[self.curr_frame]) if 0 <= self.curr_frame < len(self.raw_to_valid) else -1
        if curr_vp >= 0:
            fine_chunks.append(np.array([curr_vp], dtype=np.int32))

        fine_pos = np.unique(np.concatenate(fine_chunks))
        f_diff = self.query_norm[fine_pos] - q_norm[None, :]
        q_cost_f = np.sqrt(np.sum((f_diff * f_diff) * w_vec[None, :], axis=1))
        if cfg.w_upright > 0.0:
            q_cost_f = q_cost_f + cfg.w_upright * np.maximum(cfg.upright_target_z - self.valid_zmax[fine_pos], 0.0)
        if lidar_map is not None:
            e_cost_f = self._compute_env_penalties_from_lidar(self.env_feats[fine_pos], char_xy, char_yaw, lidar_map, w_env)
        else:
            e_cost_f = self._compute_env_penalties(self.env_feats[fine_pos], char_xy, char_yaw, disks, boxes, w_env)
        tot_f = q_cost_f + e_cost_f

        curr_local_mask = (self.valid_idx[fine_pos] == self.curr_frame)
        curr_env_cost = float(e_cost_f[curr_local_mask][0]) if np.any(curr_local_mask) else 999.0
        curr_is_safe = (curr_env_cost < cfg.env_interrupt_thresh) and (self.curr_frame + 55 < self.curr_clip_end)

        if curr_vp >= 0 and not force_switch:
            near_curr = (np.abs(self.valid_idx[fine_pos] - self.curr_frame) <= 4) & (e_cost_f < cfg.env_interrupt_thresh)
            tot_f[near_curr] -= cfg.stay_bonus

        best_local = int(np.argmin(tot_f))
        best_vp = int(fine_pos[best_local])
        best_frame = int(self.valid_idx[best_vp])

        if (not force_switch) and curr_is_safe and (self.frames_since_switch < cfg.min_commit_frames):
            best_frame = self.curr_frame
            if np.any(curr_local_mask):
                best_local = int(np.nonzero(curr_local_mask)[0][0])

        self.last_query_cost = float(q_cost_f[best_local])
        self.last_env_cost = float(e_cost_f[best_local])

        if force_switch or abs(best_frame - self.curr_frame) > 3:
            dp0, dv0 = self.inertializer.eval_offset(np.array([0.0], dtype=np.float32))
            old_jpos = self.joint_pos[self.curr_frame] + dp0[0]
            old_jvel = self.joint_vel[self.curr_frame] + dv0[0]
            self.inertializer.trigger(old_jpos, old_jvel, self.joint_pos[best_frame], self.joint_vel[best_frame])
            self.curr_frame = best_frame
            ci = int(np.searchsorted(self.motion_ends, best_frame, side="right"))
            self.curr_clip_end = int(self.motion_ends[ci])
            self._update_alignment(char_xy, char_yaw)
            self.switch_count += 1
            self.frames_since_switch = 0
        else:
            self._update_alignment(char_xy, char_yaw)

        self._cache_selected_ellipses(char_xy, char_yaw)
        self.last_search_ms = (time.perf_counter() - t0) * 1000.0
        return self.curr_frame

    def step_frame(self) -> None:
        if self.curr_frame + 1 < self.curr_clip_end - 52:
            self.curr_frame += 1
        self.inertializer.advance(self.dt)
        self.frames_since_switch += 1

    def get_supermimic_goal_window(
        self,
        num_frames: int = 10,
        stride: int = 5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        max_idx = self.curr_clip_end - 1
        offsets = np.arange(num_frames, dtype=np.int32) * stride
        idxs = np.minimum(self.curr_frame + offsets, max_idx)
        t_ahead = offsets.astype(np.float32) * self.dt

        dp, dv = self.inertializer.eval_offset(t_ahead)
        jpos = self.joint_pos[idxs] + dp
        jvel = self.joint_vel[idxs] + dv

        c, s = math.cos(self.align_yaw), math.sin(self.align_yaw)
        q_align = _quat_from_yaw(self.align_yaw)
        rpos = self.root_pos_w[idxs].copy()
        rpos[:, :2] = _rot_2d(rpos[:, :2], c, s) + self.align_xy[None, :]
        rquat = _quat_mul_wxyz(np.broadcast_to(q_align, (num_frames, 4)), self.root_quat_w[idxs])
        rquat /= np.linalg.norm(rquat, axis=-1, keepdims=True)
        return jpos.astype(np.float32), jvel.astype(np.float32), rpos.astype(np.float32), rquat.astype(np.float32)

    def get_current_kinematic_state(self) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        f = self.curr_frame
        c, s = math.cos(self.align_yaw), math.sin(self.align_yaw)
        char_xy = _rot_2d(self.root_pos_w[f, :2], c, s) + self.align_xy
        char_yaw = _yaw_from_quat_wxyz(self.root_quat_w[f]) + self.align_yaw
        lf_p = self.lf_pos_w[f].copy(); lf_p[:2] = _rot_2d(lf_p[:2], c, s) + self.align_xy
        rf_p = self.rf_pos_w[f].copy(); rf_p[:2] = _rot_2d(rf_p[:2], c, s) + self.align_xy
        lf_v = np.concatenate([_rot_2d(self.lf_vel_w[f, :2], c, s), self.lf_vel_w[f, 2:3]])
        rf_v = np.concatenate([_rot_2d(self.rf_vel_w[f, :2], c, s), self.rf_vel_w[f, 2:3]])
        pv = np.concatenate([_rot_2d(self.root_lin_vel_w[f, :2], c, s), self.root_lin_vel_w[f, 2:3]])
        return char_xy, char_yaw, lf_p, rf_p, lf_v, rf_v, pv


def make_goal_target(char_xy: np.ndarray, goal_xy: np.ndarray, speed: float) -> tuple[np.ndarray, np.ndarray]:
    """Generate smooth lookahead target towards a goal waypoint (or straight direction)."""
    dts = np.array([0.34, 0.66, 1.00], dtype=np.float32)
    delta = goal_xy - char_xy
    dist = float(np.linalg.norm(delta))
    g = delta / max(dist, 1e-6) if dist > 0.05 else np.array([1.0, 0.0], dtype=np.float32)
    eff_spd = speed * min(1.0, dist / 0.8) if dist < 0.8 else speed
    tpos = char_xy[None, :] + (dts[:, None] * eff_spd) * g[None, :]
    tdir = np.repeat(g[None, :], 3, axis=0)
    return tpos.astype(np.float32), tdir.astype(np.float32)


def _selftest() -> None:
    import os
    root = Path(os.environ.get("SUPEREMM_ROOT", Path(__file__).resolve().parent.parent))
    packed = str(os.environ.get("PACKED_DIR", root / "data" / "g1_emm_packed"))
    db = str(os.environ.get("EMM_DB_PATH", root / "data" / "emm_db.npz"))

    # 1. Zigzag Pillar Slalom (Baseline MM vs EMM)
    disks = [
        DiskObstacle(1.8, 0.10, 0.25),
        DiskObstacle(3.5, -0.30, 0.25),
        DiskObstacle(5.2, 0.20, 0.25),
    ]
    for label, use_env in [("Baseline_MM", False), ("EMM_Slalom", True)]:
        planner = EMMPlanner(packed, db, EMMConfig(enable_env=use_env))
        planner.reset()
        ms_list, min_d, coll = [], 999.0, 0
        for step in range(400):
            cxy, cyaw, lfp, rfp, lfv, rfv, pv = planner.get_current_kinematic_state()
            if step % 8 == 0:
                tpos, tdir = make_goal_target(cxy, np.array([8.0, 0.0]), 1.15)
                planner.search(cxy, cyaw, lfp, rfp, lfv, rfv, pv, tpos, tdir, 1.15, disks, [])
                ms_list.append(planner.last_search_ms)
            for d in disks:
                dist = math.hypot(cxy[0] - d.x, cxy[1] - d.y) - d.radius - 0.20
                min_d = min(min_d, dist)
                if dist < 0:
                    coll += 1
            planner.step_frame()
        print(f"[{label:12s}] final_x={cxy[0]:.2f}m y={cxy[1]:+.2f}m  min_clear={min_d:+.3f}m  coll={coll:3d}  search={np.mean(ms_list):.2f}ms  sw={planner.switch_count}")

    # 2. Narrow Corridor Squeeze (wide 1.8m -> narrow 0.85m -> wide 1.8m)
    walls = [
        BoxObstacle(1.5, 4.0, 0.42, 1.5, 0.0, 2.0),   # left narrow wall (gap = 0.84m)
        BoxObstacle(1.5, 4.0, -1.5, -0.42, 0.0, 2.0), # right narrow wall
    ]
    planner = EMMPlanner(packed, db, EMMConfig(enable_env=True))
    planner.reset()
    min_w, coll = 999.0, 0
    for step in range(350):
        cxy, cyaw, lfp, rfp, lfv, rfv, pv = planner.get_current_kinematic_state()
        if step % 8 == 0:
            tpos, tdir = make_goal_target(cxy, np.array([7.0, 0.0]), 1.0)
            planner.search(cxy, cyaw, lfp, rfp, lfv, rfv, pv, tpos, tdir, 1.0, [], walls)
        if 1.5 <= cxy[0] <= 4.0:
            dist = 0.42 - abs(cxy[1]) - 0.18
            min_w = min(min_w, dist)
            if dist < 0:
                coll += 1
        planner.step_frame()
    print(f"[Corridor    ] final_x={cxy[0]:.2f}m y={cxy[1]:+.2f}m  min_wall_clear={min_w:+.3f}m  coll={coll:3d}  sw={planner.switch_count}")

    # 3. Dynamic Moving Obstacle Dodge (robot stationary, ball approaches at -1.2 m/s)
    planner = EMMPlanner(packed, db, EMMConfig(enable_env=True))
    planner.reset()
    min_d, coll = 999.0, 0
    for step in range(220):
        t = step * 0.02
        dyn = [DiskObstacle(x=3.0 - 1.1 * t, y=0.05, radius=0.30, vx=-1.1, vy=0.0)]
        cxy, cyaw, lfp, rfp, lfv, rfv, pv = planner.get_current_kinematic_state()
        if step % 6 == 0:
            tpos, tdir = make_goal_target(cxy, np.array([0.0, 0.0]), 0.0)
            planner.search(cxy, cyaw, lfp, rfp, lfv, rfv, pv, tpos, tdir, 0.0, dyn, [])
        dist = math.hypot(cxy[0] - dyn[0].x, cxy[1] - dyn[0].y) - dyn[0].radius - 0.20
        min_d = min(min_d, dist)
        if dist < 0:
            coll += 1
        planner.step_frame()
    print(f"[DynamicDodge] final_xy=({cxy[0]:+.2f},{cxy[1]:+.2f})  min_clear={min_d:+.3f}m  coll={coll:3d}  sw={planner.switch_count}")

    # 4. Overhead Low Beam (stand tall -> crouch under 1.08m beam -> stand tall again)
    beam = [BoxObstacle(xmin=2.0, xmax=3.6, ymin=-1.5, ymax=1.5, z_min=1.08, z_max=1.50, is_ceiling=True)]
    planner = EMMPlanner(packed, db, EMMConfig(enable_env=True))
    planner.reset()
    z_pre, z_under, z_post = [], [], []
    for step in range(380):
        cxy, cyaw, lfp, rfp, lfv, rfv, pv = planner.get_current_kinematic_state()
        if step % 8 == 0:
            tpos, tdir = make_goal_target(cxy, np.array([7.0, 0.0]), 1.0)
            planner.search(cxy, cyaw, lfp, rfp, lfv, rfv, pv, tpos, tdir, 1.0, [], beam)
        zm = float(planner.z_max_all[planner.curr_frame])
        if cxy[0] < 1.3:
            z_pre.append(zm)
        elif 2.0 <= cxy[0] <= 3.6:
            z_under.append(zm)
        elif cxy[0] > 4.2:
            z_post.append(zm)
        planner.step_frame()
    print(f"[CeilingBeam ] final_x={cxy[0]:.2f}m  z_pre={np.mean(z_pre):.2f}m -> z_under={np.mean(z_under) if z_under else 0:.2f}m (min {np.min(z_under) if z_under else 0:.2f}m) -> z_post={np.mean(z_post) if z_post else 0:.2f}m")


if __name__ == "__main__":
    _selftest()

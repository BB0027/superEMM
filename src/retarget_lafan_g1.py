"""Parallel GMR retargeting of selected flat LAFAN1 BVH clips to Unitree G1 29-DoF
at 50 Hz, with ground-contact alignment, verified left-right mirror augmentation,
and packing into SuperMimic / mjlab MotionLoader directory format.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

ROOT_DIR = Path(os.environ.get("SUPEREMM_ROOT", Path(__file__).resolve().parent.parent))
GMR_ROOT = Path(os.environ.get("GMR_ROOT", ROOT_DIR.parent / "gmr"))
sys.path.insert(0, str(GMR_ROOT))

LAFAN_DIR = Path(os.environ.get("LAFAN_DIR", ROOT_DIR / "data" / "lafan1"))
GMR_G1_XML = os.environ.get("GMR_G1_XML", str(GMR_ROOT / "assets" / "unitree_g1" / "g1_mocap_29dof.xml"))
OUT_CLIPS_DIR = Path(os.environ.get("OUT_CLIPS_DIR", ROOT_DIR / "data" / "clips"))
OUT_PACKED_DIR = Path(os.environ.get("OUT_PACKED_DIR", ROOT_DIR / "data" / "g1_emm_packed"))

SELECTED_BVHS = [
    "walk1_subject1.bvh",
    "walk1_subject2.bvh",
    "walk1_subject5.bvh",
    "walk2_subject1.bvh",
    "walk3_subject2.bvh",
    "walk3_subject5.bvh",
    "walk4_subject1.bvh",
    "run1_subject2.bvh",
    "run1_subject5.bvh",
]

JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


def build_mirror_map(xml_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Derive exact left-right swap indices and sign flips from MuJoCo joint axes."""
    model = mj.MjModel.from_xml_path(xml_path)
    names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, i) for i in range(1, model.njnt)]
    assert names == JOINT_NAMES, f"Joint order mismatch: {names}"
    name_to_idx = {n: i for i, n in enumerate(names)}
    perm = np.zeros(len(names), dtype=np.int64)
    sign = np.ones(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        if name.startswith("left_"):
            partner = "right_" + name[len("left_"):]
        elif name.startswith("right_"):
            partner = "left_" + name[len("right_"):]
        else:
            partner = name
        perm[i] = name_to_idx[partner]
        axis = model.jnt_axis[i + 1]  # +1 for freejoint
        # XZ-plane reflection: Y-axis rotation keeps sign, X/Z-axis rotations negate.
        if abs(axis[1]) > 0.5:
            sign[i] = 1.0
        else:
            sign[i] = -1.0
    return perm, sign


def verify_mirror_with_fk(xml_path: str, perm: np.ndarray, sign: np.ndarray) -> None:
    """Assert via MuJoCo FK that mirrored pose reflects all left/right links across XZ plane."""
    model = mj.MjModel.from_xml_path(xml_path)
    data = mj.MjData(model)
    rng = np.random.default_rng(42)
    root_pos = np.array([0.3, 0.4, 0.8])
    root_quat = R.from_euler("xyz", [0.15, -0.2, 0.7]).as_quat(scalar_first=True)
    jpos = rng.uniform(-0.4, 0.4, size=29)

    data.qpos[:3] = root_pos
    data.qpos[3:7] = root_quat
    data.qpos[7:] = jpos
    mj.mj_forward(model, data)
    lf1 = data.body("left_ankle_roll_link").xpos.copy()
    rf1 = data.body("right_ankle_roll_link").xpos.copy()
    lh1 = data.body("left_wrist_yaw_link").xpos.copy()
    rh1 = data.body("right_wrist_yaw_link").xpos.copy()

    m_root_pos = np.array([root_pos[0], -root_pos[1], root_pos[2]])
    m_root_quat = np.array([root_quat[0], -root_quat[1], root_quat[2], -root_quat[3]])
    m_jpos = jpos[perm] * sign
    data.qpos[:3] = m_root_pos
    data.qpos[3:7] = m_root_quat
    data.qpos[7:] = m_jpos
    mj.mj_forward(model, data)
    lf2 = data.body("left_ankle_roll_link").xpos.copy()
    rf2 = data.body("right_ankle_roll_link").xpos.copy()
    lh2 = data.body("left_wrist_yaw_link").xpos.copy()
    rh2 = data.body("right_wrist_yaw_link").xpos.copy()

    refl = np.array([1.0, -1.0, 1.0])
    err = max(
        np.linalg.norm(lf2 - rf1 * refl),
        np.linalg.norm(rf2 - lf1 * refl),
        np.linalg.norm(lh2 - rh1 * refl),
        np.linalg.norm(rh2 - lh1 * refl),
    )
    assert err < 1e-4, f"Mirror FK verification failed: max err={err:.6f}"
    print(f"[VERIFY] Mirror FK symmetry passed (max_err={err:.2e} m)", flush=True)


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], axis=-1)


def compute_motion_dict(
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    input_fps: float = 30.0,
    output_fps: float = 50.0,
) -> dict[str, np.ndarray]:
    """Resample 30Hz -> 50Hz (SLERP for root quat, lerp for pos/joints) and compute velocities
    matching mjlab.scripts.csv_to_npz exactly.
    """
    n_in = len(root_pos)
    dur = (n_in - 1) / input_fps
    dt_out = 1.0 / output_fps
    n_out = int(np.floor(dur / dt_out + 1e-6)) + 1
    t_in = np.arange(n_in, dtype=np.float64) / input_fps
    t_out = np.arange(n_out, dtype=np.float64) * dt_out
    t_out = np.clip(t_out, 0.0, t_in[-1])

    # Ensure quaternion hemisphere continuity before SLERP
    q = root_quat_wxyz.astype(np.float64).copy()
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for i in range(1, len(q)):
        if np.dot(q[i - 1], q[i]) < 0:
            q[i] = -q[i]

    # scipy Rotation uses xyzw unless scalar_first=True
    slerp = Slerp(t_in, R.from_quat(q, scalar_first=True))
    q_out = slerp(t_out).as_quat(scalar_first=True)
    # Re-enforce hemisphere continuity
    for i in range(1, len(q_out)):
        if np.dot(q_out[i - 1], q_out[i]) < 0:
            q_out[i] = -q_out[i]

    p_out = np.stack([np.interp(t_out, t_in, root_pos[:, d]) for d in range(3)], axis=-1)
    j_out = np.stack([np.interp(t_out, t_in, joint_pos[:, d]) for d in range(joint_pos.shape[1])], axis=-1)

    # Shift initial XY to origin for cleanliness (keep Z intact)
    p_out[:, 0] -= p_out[0, 0]
    p_out[:, 1] -= p_out[0, 1]

    # Velocities matching mjlab csv_to_npz.py
    lin_vel = np.gradient(p_out, dt_out, axis=0)
    j_vel = np.gradient(j_out, dt_out, axis=0)

    # SO(3) central difference in world frame: q_next * conj(q_prev)
    q_prev = q_out[:-2]
    q_next = q_out[2:]
    q_prev_conj = q_prev.copy()
    q_prev_conj[:, 1:] *= -1.0
    q_rel = quat_mul_wxyz(q_next, q_prev_conj)
    # Shortest arc
    neg = q_rel[:, 0] < 0
    q_rel[neg] *= -1.0
    rotvec = R.from_quat(q_rel, scalar_first=True).as_rotvec()
    ang_vel = rotvec / (2.0 * dt_out)
    ang_vel = np.concatenate([ang_vel[:1], ang_vel, ang_vel[-1:]], axis=0)

    return {
        "fps": np.array([output_fps], dtype=np.float32),
        "joint_names": np.array(JOINT_NAMES),
        "root_pos_w": p_out.astype(np.float32),
        "root_quat_w": q_out.astype(np.float32),
        "root_lin_vel_w": lin_vel.astype(np.float32),
        "root_ang_vel_w": ang_vel.astype(np.float32),
        "joint_pos": j_out.astype(np.float32),
        "joint_vel": j_vel.astype(np.float32),
    }


def align_ground_height(root_pos: np.ndarray, root_quat: np.ndarray, joint_pos: np.ndarray, xml_path: str) -> np.ndarray:
    """Align clip height so standing foot sole rests on z=0 using MuJoCo FK on ankle_roll links."""
    model = mj.MjModel.from_xml_path(xml_path)
    data = mj.MjData(model)
    lf_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rf_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    # Measure foot sole offset below ankle_roll_link at default pose (approx 0.032-0.036 m for G1)
    # Compute exact minimum geom z at neutral pose (root_z=1.0)
    data.qpos[:] = 0.0
    data.qpos[2] = 1.0
    data.qpos[3] = 1.0
    mj.mj_forward(model, data)
    ankle_z0 = min(data.xpos[lf_id, 2], data.xpos[rf_id, 2])
    # Collect geom bottom z on ankle_roll links
    sole_offset = 0.035
    for gid in range(model.ngeom):
        if model.geom_bodyid[gid] in (lf_id, rf_id):
            gz = data.geom_xpos[gid, 2]
            # conservative radius for sphere/capsule/box
            r = model.geom_size[gid, 0] if model.geom_type[gid] in (mj.mjtGeom.mjGEOM_SPHERE, mj.mjtGeom.mjGEOM_CAPSULE) else model.geom_size[gid, 2]
            sole_offset = max(sole_offset, ankle_z0 - (gz - r))
    # Cap sole_offset reasonably (G1 ankle-to-sole is ~0.035m)
    sole_offset = float(np.clip(sole_offset, 0.030, 0.050))

    min_zs = []
    step = max(1, len(root_pos) // 800)
    for i in range(0, len(root_pos), step):
        data.qpos[:3] = root_pos[i]
        data.qpos[3:7] = root_quat[i]
        data.qpos[7:] = joint_pos[i]
        mj.mj_kinematics(model, data)
        min_zs.append(min(data.xpos[lf_id, 2], data.xpos[rf_id, 2]) - sole_offset)
    z_floor = float(np.percentile(min_zs, 3))
    aligned = root_pos.copy()
    aligned[:, 2] -= z_floor
    return aligned, z_floor, sole_offset


def retarget_one(bvh_name: str) -> str:
    t0 = time.time()
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.utils.lafan1 import load_bvh_file

    stem = Path(bvh_name).stem
    out_orig = OUT_CLIPS_DIR / f"{stem}.npz"
    out_mir = OUT_CLIPS_DIR / f"{stem}_mirror.npz"
    if out_orig.exists() and out_mir.exists():
        return f"[SKIP] {stem} already exists"

    bvh_path = LAFAN_DIR / bvh_name
    frames, human_height = load_bvh_file(str(bvh_path))
    # Trim 15 frames (0.5s) at start/end to avoid T-pose artifacts
    frames = frames[15:-15]

    retargeter = GeneralMotionRetargeting(
        src_human="bvh_lafan1",
        tgt_robot="unitree_g1",
        actual_human_height=human_height,
    )
    qpos_list = []
    for f in frames:
        qpos = retargeter.retarget(f)
        qpos_list.append(qpos)
    qpos_arr = np.asarray(qpos_list, dtype=np.float64)

    root_pos = qpos_arr[:, :3]
    root_quat = qpos_arr[:, 3:7]
    joint_pos = qpos_arr[:, 7:]

    # Align ground height
    root_pos, z_floor, sole_off = align_ground_height(root_pos, root_quat, joint_pos, GMR_G1_XML)

    # Save original 50Hz
    d_orig = compute_motion_dict(root_pos, root_quat, joint_pos, input_fps=30.0, output_fps=50.0)
    np.savez(out_orig, **d_orig)

    # Mirror augmentation
    perm, sign = build_mirror_map(GMR_G1_XML)
    m_root_pos = root_pos.copy()
    m_root_pos[:, 1] *= -1.0
    m_root_quat = root_quat.copy()
    m_root_quat[:, 1] *= -1.0
    m_root_quat[:, 3] *= -1.0
    m_joint_pos = joint_pos[:, perm] * sign[None, :]
    d_mir = compute_motion_dict(m_root_pos, m_root_quat, m_joint_pos, input_fps=30.0, output_fps=50.0)
    np.savez(out_mir, **d_mir)

    dt = time.time() - t0
    return f"[OK] {stem:18s} {len(frames):4d}->2x{len(d_orig['joint_pos']):5d} frames @50Hz  z_floor={z_floor:+.3f} (sole={sole_off:.3f})  ({dt:.1f}s)"


def pack_all() -> None:
    MOTION_FIELDS = (
        "root_pos_w",
        "root_quat_w",
        "root_lin_vel_w",
        "root_ang_vel_w",
        "joint_pos",
        "joint_vel",
    )
    files = sorted(OUT_CLIPS_DIR.glob("*.npz"))
    assert len(files) == 2 * len(SELECTED_BVHS), f"Expected {2*len(SELECTED_BVHS)} clips, got {len(files)}"
    clips = []
    names = []
    for f in files:
        with np.load(f) as data:
            clips.append({k: data[k].copy() for k in MOTION_FIELDS})
        names.append(f.stem)
    OUT_PACKED_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_PACKED_DIR / "joint_names.json").write_text(json.dumps(JOINT_NAMES))
    (OUT_PACKED_DIR / "motion_names.json").write_text(json.dumps(names))
    np.save(OUT_PACKED_DIR / "fps.npy", np.array([50.0], dtype=np.float32))
    lengths = [len(c["joint_pos"]) for c in clips]
    np.save(OUT_PACKED_DIR / "motion_ends.npy", np.cumsum(lengths))
    for field in MOTION_FIELDS:
        arr = np.concatenate([c[field] for c in clips], axis=0)
        np.save(OUT_PACKED_DIR / f"{field}.npy", arr)
    total_frames = sum(lengths)
    print(f"[PACKED] {len(files)} clips, {total_frames} frames ({total_frames/50.0/60.0:.1f} min) -> {OUT_PACKED_DIR}", flush=True)


def main() -> None:
    OUT_CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    perm, sign = build_mirror_map(GMR_G1_XML)
    verify_mirror_with_fk(GMR_G1_XML, perm, sign)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=len(SELECTED_BVHS)) as ex:
        for res in ex.map(retarget_one, SELECTED_BVHS):
            print(res, flush=True)
    pack_all()
    print(f"[ALL DONE] Total wall time: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

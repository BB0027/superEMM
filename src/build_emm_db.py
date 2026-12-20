"""Offline preprocessing for Environment-aware Motion Matching (SIGGRAPH Asia 2025)
adapted for Unitree G1 29-DoF at 50 Hz.

Computes per-frame:
  - Query features z^q (27D): local-frame feet+pelvis 3D lin vel (9), feet 3D pos (6),
    future 2D root pos at [17, 33, 50] frames (6), future 2D root heading dirs (6).
  - Environment features z^e: for lookahead offsets [8, 17, 33, 50] frames
    (0.16, 0.34, 0.66, 1.00 s), local-frame 2D body ellipse (cx, cy, ax, ay, b)
    fitted by projecting all G1 links onto movement axis & normal + link radius margin,
    and vertical body envelope (z_min, z_max).
  - Representative sparse frame indices (Section 5.4.2 temporal coherence).
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT_DIR = Path(os.environ.get("SUPEREMM_ROOT", Path(__file__).resolve().parent.parent))
GMR_ROOT = Path(os.environ.get("GMR_ROOT", ROOT_DIR.parent / "gmr"))
PACKED_DIR = Path(os.environ.get("PACKED_DIR", ROOT_DIR / "data" / "g1_emm_packed"))
G1_XML = os.environ.get("GMR_G1_XML", str(GMR_ROOT / "assets" / "unitree_g1" / "g1_mocap_29dof.xml"))
OUT_DB = Path(os.environ.get("EMM_DB_PATH", ROOT_DIR / "data" / "emm_db.npz"))

FPS = 50.0
DT = 1.0 / FPS
QUERY_OFFSETS = (17, 33, 50)        # 0.34s, 0.66s, 1.00s (~paper's 20/40/60 @ 60Hz)
ENV_OFFSETS = (8, 17, 33, 50)       # 0.16s, 0.34s, 0.66s, 1.00s (extra near check for safety)
MAX_LOOKAHEAD = 55                  # valid frames need >= 55 frames before clip end
LINK_RADIUS_MARGIN = 0.07           # G1 limb/torso physical shell radius (m)
HEAD_TOP_OFFSET = 0.12              # torso/head top clearance above highest body origin (m)
SOLE_OFFSET = 0.035                 # foot sole below ankle_roll_link origin (m)


def quat_to_fwd_xy(q_wxyz: np.ndarray) -> np.ndarray:
    """Pelvis local +X axis projected onto XY plane and normalized. Shape (T, 2)."""
    w, x, y, z = q_wxyz[:, 0], q_wxyz[:, 1], q_wxyz[:, 2], q_wxyz[:, 3]
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + w * z)
    norm = np.hypot(fx, fy)
    norm = np.where(norm < 1e-6, 1.0, norm)
    return np.stack([fx / norm, fy / norm], axis=-1)


def _fk_chunk(args: tuple[int, int, str, str]) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-frame FK body geometry for slice [s, e) in a worker process."""
    s, e, packed_dir, xml_path = args
    pdir = Path(packed_dir)
    root_pos = np.load(pdir / "root_pos_w.npy", mmap_mode="r")[s:e]
    root_quat = np.load(pdir / "root_quat_w.npy", mmap_mode="r")[s:e]
    joint_pos = np.load(pdir / "joint_pos.npy", mmap_mode="r")[s:e]

    model = mj.MjModel.from_xml_path(xml_path)
    data = mj.MjData(model)

    lf_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rf_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    # All robot bodies except world (0)
    body_ids = np.arange(1, model.nbody, dtype=np.int32)
    n = e - s
    lf_pos = np.empty((n, 3), dtype=np.float32)
    rf_pos = np.empty((n, 3), dtype=np.float32)
    # Per-frame body cloud projected into world XY (we compute ellipses next using motion dir)
    # Wait: computing ellipse per frame only needs all body xpos relative to root_xy!
    # Store all body xpos? nbody ~30, 214k*30*3*4B = 77MB - tiny! Actually we can directly
    # return per-frame body_xy_rel (n, nbody, 2) or compute ellipse directly if we pass vel_xy!
    all_xy = np.empty((n, len(body_ids), 2), dtype=np.float32)
    z_min = np.empty(n, dtype=np.float32)
    z_max = np.empty(n, dtype=np.float32)

    for i in range(n):
        data.qpos[:3] = root_pos[i]
        data.qpos[3:7] = root_quat[i]
        data.qpos[7:] = joint_pos[i]
        mj.mj_kinematics(model, data)
        xpos = data.xpos[body_ids]
        lf_pos[i] = data.xpos[lf_id]
        rf_pos[i] = data.xpos[rf_id]
        all_xy[i] = xpos[:, :2]
        z_min[i] = min(data.xpos[lf_id, 2], data.xpos[rf_id, 2]) - SOLE_OFFSET
        z_max[i] = float(xpos[:, 2].max()) + HEAD_TOP_OFFSET

    return s, e, lf_pos, rf_pos, all_xy, z_min, z_max


def world_to_char_2d(pts_w: np.ndarray, orig_xy: np.ndarray, fwd_xy: np.ndarray) -> np.ndarray:
    """Rotate/translate 2D world points into character local frame (X=forward, Y=left)."""
    # fwd = (c, s), left = (-s, c)
    dx = pts_w[..., 0] - orig_xy[..., 0]
    dy = pts_w[..., 1] - orig_xy[..., 1]
    c = fwd_xy[..., 0]
    s = fwd_xy[..., 1]
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    return np.stack([lx, ly], axis=-1)


def world_vec_to_char_2d(vec_w: np.ndarray, fwd_xy: np.ndarray) -> np.ndarray:
    c = fwd_xy[..., 0]
    s = fwd_xy[..., 1]
    lx = c * vec_w[..., 0] + s * vec_w[..., 1]
    ly = -s * vec_w[..., 0] + c * vec_w[..., 1]
    return np.stack([lx, ly], axis=-1)


def world_vec_to_char_3d(vec_w: np.ndarray, fwd_xy: np.ndarray) -> np.ndarray:
    xy = world_vec_to_char_2d(vec_w[..., :2], fwd_xy)
    return np.concatenate([xy, vec_w[..., 2:3]], axis=-1)


def main() -> None:
    t0 = time.time()
    root_pos = np.load(PACKED_DIR / "root_pos_w.npy").astype(np.float32)
    root_quat = np.load(PACKED_DIR / "root_quat_w.npy").astype(np.float32)
    root_lin_vel = np.load(PACKED_DIR / "root_lin_vel_w.npy").astype(np.float32)
    motion_ends = np.load(PACKED_DIR / "motion_ends.npy").astype(np.int64)
    motion_names = json.loads((PACKED_DIR / "motion_names.json").read_text())
    T = len(root_pos)
    print(f"[INFO] Loaded packed motions: T={T} frames across {len(motion_names)} clips", flush=True)

    # 1. Parallel MuJoCo FK across all frames
    n_workers = 16
    chunks = []
    step = (T + n_workers - 1) // n_workers
    for w in range(n_workers):
        s = w * step
        e = min(T, s + step)
        if s < e:
            chunks.append((s, e, str(PACKED_DIR), G1_XML))

    lf_pos_w = np.empty((T, 3), dtype=np.float32)
    rf_pos_w = np.empty((T, 3), dtype=np.float32)
    z_min_all = np.empty(T, dtype=np.float32)
    z_max_all = np.empty(T, dtype=np.float32)
    body_xy_all = None

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s, e, lf, rf, bxy, zmin, zmax in ex.map(_fk_chunk, chunks):
            lf_pos_w[s:e] = lf
            rf_pos_w[s:e] = rf
            z_min_all[s:e] = zmin
            z_max_all[s:e] = zmax
            if body_xy_all is None:
                body_xy_all = np.empty((T, bxy.shape[1], 2), dtype=np.float32)
            body_xy_all[s:e] = bxy

    print(f"[INFO] FK complete in {time.time()-t0:.1f}s. z_max range: [{z_max_all.min():.2f}, {np.percentile(z_max_all,5):.2f}, {np.percentile(z_max_all,95):.2f}, {z_max_all.max():.2f}]", flush=True)

    # 2. Per-clip finite-difference velocities for feet + movement direction for ellipses
    starts = np.concatenate([[0], motion_ends[:-1]])
    lf_vel_w = np.zeros_like(lf_pos_w)
    rf_vel_w = np.zeros_like(rf_pos_w)
    fwd_xy = quat_to_fwd_xy(root_quat)
    move_dir_w = np.zeros((T, 2), dtype=np.float32)
    valid_mask = np.zeros(T, dtype=bool)
    clip_ids = np.zeros(T, dtype=np.int32)

    for ci, (cs, ce) in enumerate(zip(starts, motion_ends)):
        clip_ids[cs:ce] = ci
        lf_vel_w[cs:ce] = np.gradient(lf_pos_w[cs:ce], DT, axis=0)
        rf_vel_w[cs:ce] = np.gradient(rf_pos_w[cs:ce], DT, axis=0)
        # Movement direction from 0.16s window (or heading when slow)
        disp = np.zeros((ce - cs, 2), dtype=np.float32)
        h = 8
        if ce - cs > h:
            disp[:-h] = root_pos[cs + h : ce, :2] - root_pos[cs : ce - h, :2]
            disp[-h:] = disp[-h - 1]
        dnorm = np.hypot(disp[:, 0], disp[:, 1])
        # If moving > 0.20 m/s (0.032 m in 0.16s), align ellipse major axis with movement dir
        moving = dnorm > 0.032
        md = fwd_xy[cs:ce].copy()
        md[moving] = disp[moving] / dnorm[moving, None]
        move_dir_w[cs:ce] = md
        if ce - cs > MAX_LOOKAHEAD + 2:
            valid_mask[cs : ce - MAX_LOOKAHEAD] = True

    # 3. Compute per-frame world 2D ellipse: center, major axis unit u, semi-major a, semi-minor b
    # Center = mean of min/max projection along u and v around root_xy
    root_xy = root_pos[:, :2]
    rel_bxy = body_xy_all - root_xy[:, None, :]  # (T, B, 2)
    u_w = move_dir_w  # (T, 2)
    v_w = np.stack([-u_w[:, 1], u_w[:, 0]], axis=-1)
    proj_u = np.einsum("tbd,td->tb", rel_bxy, u_w)  # (T, B)
    proj_v = np.einsum("tbd,td->tb", rel_bxy, v_w)  # (T, B)
    u_min, u_max = proj_u.min(axis=1), proj_u.max(axis=1)
    v_min, v_max = proj_v.min(axis=1), proj_v.max(axis=1)
    cu = 0.5 * (u_min + u_max)
    cv = 0.5 * (v_min + v_max)
    ell_center_w = root_xy + cu[:, None] * u_w + cv[:, None] * v_w
    ell_a = np.maximum(0.5 * (u_max - u_min) + LINK_RADIUS_MARGIN, 0.14).astype(np.float32)
    ell_b = np.maximum(0.5 * (v_max - v_min) + LINK_RADIUS_MARGIN, 0.14).astype(np.float32)
    # Paper convention: semi-major axis vector (aligned with move_dir), semi-minor scalar
    # Note: when sidestepping, body width along move_dir (u) is thinner than perpendicular (v) —
    # keeping u aligned with move_dir and storing (a along u, b along v) preserves exact orientation!
    print(f"[INFO] Ellipse stats: a=[{np.percentile(ell_a,5):.2f}, {np.percentile(ell_a,50):.2f}, {np.percentile(ell_a,95):.2f}] m, "
          f"b=[{np.percentile(ell_b,5):.2f}, {np.percentile(ell_b,50):.2f}, {np.percentile(ell_b,95):.2f}] m", flush=True)

    # 4. Assemble Query Features (27D) & Environment Features (4 x 7D) for valid indices
    valid_idx = np.nonzero(valid_mask)[0].astype(np.int32)
    N = len(valid_idx)
    orig_xy = root_xy[valid_idx]
    orig_fwd = fwd_xy[valid_idx]

    z_v_lf = world_vec_to_char_3d(lf_vel_w[valid_idx], orig_fwd)
    z_v_rf = world_vec_to_char_3d(rf_vel_w[valid_idx], orig_fwd)
    z_v_hip = world_vec_to_char_3d(root_lin_vel[valid_idx], orig_fwd)
    z_v = np.concatenate([z_v_lf, z_v_rf, z_v_hip], axis=-1)  # (N, 9)

    lf_rel_w = lf_pos_w[valid_idx].copy()
    lf_rel_w[:, :2] -= orig_xy
    rf_rel_w = rf_pos_w[valid_idx].copy()
    rf_rel_w[:, :2] -= orig_xy
    z_f = np.concatenate([
        world_vec_to_char_3d(lf_rel_w, orig_fwd),
        world_vec_to_char_3d(rf_rel_w, orig_fwd),
    ], axis=-1)  # (N, 6)

    zp_list, zd_list = [], []
    for off in QUERY_OFFSETS:
        fidx = valid_idx + off
        zp_list.append(world_to_char_2d(root_xy[fidx], orig_xy, orig_fwd))
        zd_list.append(world_vec_to_char_2d(fwd_xy[fidx], orig_fwd))
    z_p = np.concatenate(zp_list, axis=-1)  # (N, 6)
    z_d = np.concatenate(zd_list, axis=-1)  # (N, 6)

    query_raw = np.concatenate([z_v, z_f, z_p, z_d], axis=-1).astype(np.float32)  # (N, 27)

    # Standardize per feature-group scalar std (paper Section 4.1.1 / Holden 2020)
    # Using per-group RMS std keeps X/Y isotropic!
    slices = [(0, 9), (9, 15), (15, 21), (21, 27)]
    q_mean = query_raw.mean(axis=0).astype(np.float32)
    q_std = np.ones(27, dtype=np.float32)
    for a0, a1 in slices:
        g_std = float(np.sqrt(np.mean((query_raw[:, a0:a1] - q_mean[a0:a1]) ** 2)))
        q_std[a0:a1] = max(g_std, 1e-4)
    query_norm = ((query_raw - q_mean) / q_std).astype(np.float32)

    # Environment features in character local space: shape (N, len(ENV_OFFSETS), 7)
    # [cx_l, cy_l, ux_l, uy_l, a, b, z_max] + also store z_min separately or as 8th dim!
    env_feats = np.empty((N, len(ENV_OFFSETS), 8), dtype=np.float32)
    for k, off in enumerate(ENV_OFFSETS):
        fidx = valid_idx + off
        c_l = world_to_char_2d(ell_center_w[fidx], orig_xy, orig_fwd)
        u_l = world_vec_to_char_2d(u_w[fidx], orig_fwd)
        env_feats[:, k, 0:2] = c_l
        env_feats[:, k, 2:4] = u_l
        env_feats[:, k, 4] = ell_a[fidx]
        env_feats[:, k, 5] = ell_b[fidx]
        env_feats[:, k, 6] = z_min_all[fidx]
        env_feats[:, k, 7] = z_max_all[fidx]

    # 5. Sparse representative indices (Section 5.4.2: min stride=6 frames, min feature diff >= 5% range)
    feat_range = np.maximum(query_norm.max(axis=0) - query_norm.min(axis=0), 1e-3)
    thresh_vec = 0.05 * feat_range
    min_stride = 6
    rep_pos = []  # positions inside [0, N)
    last_p = -999999
    last_clip = -1
    for p in range(N):
        c = clip_ids[valid_idx[p]]
        if c != last_clip:
            rep_pos.append(p)
            last_p = p
            last_clip = c
            continue
        if p - last_p >= min_stride:
            if np.any(np.abs(query_norm[p] - query_norm[last_p]) >= thresh_vec):
                rep_pos.append(p)
                last_p = p
    rep_pos = np.asarray(rep_pos, dtype=np.int32)
    print(f"[INFO] Built DB: N={N} valid poses, {len(rep_pos)} representative poses ({100.0*len(rep_pos)/N:.1f}%)", flush=True)

    np.savez(
        OUT_DB,
        valid_idx=valid_idx,
        clip_ids=clip_ids[valid_idx],
        query_norm=query_norm,
        q_mean=q_mean,
        q_std=q_std,
        env_feats=env_feats,
        rep_pos=rep_pos,
        query_offsets=np.array(QUERY_OFFSETS, dtype=np.int32),
        env_offsets=np.array(ENV_OFFSETS, dtype=np.int32),
        fps=np.array([FPS], dtype=np.float32),
        lf_pos_w=lf_pos_w,
        rf_pos_w=rf_pos_w,
        lf_vel_w=lf_vel_w,
        rf_vel_w=rf_vel_w,
        fwd_xy=fwd_xy,
        z_max_all=z_max_all,
    )
    print(f"[SAVED] {OUT_DB} ({OUT_DB.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Simulated Unitree G1 Livox Mid-360 LiDAR & Online Local ESDF/Height Perception.

Zero-cheat design (directly transferable to real Unitree G1 + Livox Mid-360 + FAST-LIO2):
  1. SimLivoxMid360 casts physical rays via MuJoCo mj_multiRay from G1's head-mounted
     inverted Mid-360 pose (360 deg H x [-52 deg, +7 deg] V, 10 Hz, range noise, dropout,
     min-range blind zone, and real self-occlusion against robot limbs).
  2. Outputs ONLY raw 3D point clouds (NO geom IDs, obstacle lists, or ground-truth velocities).
  3. LidarLocalMap consumes the raw point cloud + robot kinematics/odometry to maintain:
       - Kinematic FK self-body filtering (removes hits on robot's own links),
       - Ground segmentation relative to estimated foot floor height,
       - Robo-centric 3D local voxel grid (8m x 8m, 4cm XY x 6cm Z) with polar free-space
         visibility clearing (eliminates ghost trails from moving obstacles while retaining
         overhead beams inside the Mid-360 vertical blind cone!),
       - Dual-layer extraction:
           * body_occ (z in [0.12, 0.92] m) -> exact 2D ESDF (m) via Euclidean distance transform
           * ceil_z   (z in [0.92, 1.65] m where body layer is free) -> overhead headroom map (m)
       - Online dynamic obstacle clustering & velocity tracking (connected components +
         nearest-neighbor association + front-surface centroid compensation + EMA velocity).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import mujoco as mj
import numpy as np
import scipy.ndimage as ndi


@dataclass
class LivoxMid360Config:
    """Realistic Unitree G1 head-mounted inverted Livox Mid-360 parameters."""
    # Mounted at top-front of robot/torso_link (G1 head height ~1.25 m standing)
    mount_pos_torso: tuple[float, float, float] = (0.04, 0.0, 0.42)
    # Inverted mount: vertical FOV [-52 deg, +7 deg] covers ground, body obstacles, and overhangs
    fov_v_min_deg: float = -52.0
    fov_v_max_deg: float = 7.0
    n_az: int = 180              # 2 deg azimuth spacing
    n_el: int = 20               # ~3.1 deg elevation spacing -> 3600 rays/scan
    min_range: float = 0.10      # Mid-360 physical blind zone (10 cm)
    max_range: float = 12.0      # Local perception cutoff
    range_noise_std: float = 0.015  # 1.5 cm Gaussian range noise
    dropout_prob: float = 0.02   # 2% random ray dropout
    non_rep_jitter: bool = True  # Emulate Livox non-repetitive per-scan phase shift
    scan_hz: float = 10.0        # Native Livox Mid-360 scan frequency
    # Optional FAST-LIO2 odometry noise (0.0 = clean pose; >0 for robustness stress tests)
    odom_pos_std: float = 0.0
    odom_yaw_std: float = 0.0


@dataclass
class LocalMapConfig:
    """Robo-centric 3D voxel & 2.5D ESDF + ceiling map parameters."""
    grid_size_m: float = 8.0     # 8m x 8m local map (+/- 4m around robot)
    res_xy: float = 0.04         # 4 cm XY resolution -> 200 x 200 grid
    z_min: float = 0.12          # Ignore floor hits below 12 cm above ground
    z_body_max: float = 0.96     # Solid body-blocking obstacles (must walk around)
    z_ceil_max: float = 1.65     # Walkable-under overhead obstacles (can duck under)
    res_z: float = 0.06          # 6 cm Z voxel height
    # Self-body kinematic FK filter extra margin around each robot collision geom's rbound
    self_filter_margin: float = 0.055
    # Polar visibility clearing & persistence
    n_vis_bins: int = 180
    vis_clear_margin: float = 0.16   # Clear stale body cells strictly closer than ray hit - margin
    body_ttl_s: float = 2.0          # Decay unobserved body cells after 2s
    ceil_ttl_s: float = 4.5          # Retain overhead beams while robot ducks under (+7 deg blind cone!)
    ceil_wall_excl_m: float = 0.22   # Reject overhead points directly atop solid vertical walls/pillars
    ceil_dilate_m: float = 0.26      # Conservative footprint headroom dilation radius
    ceil_ramp_dilate_m: float = 0.48 # Outer approach ramp radius for smooth anticipatory crouching
    # Dynamic cluster tracker
    dyn_min_cells: int = 3
    dyn_max_extent_m: float = 0.82   # Exclude walls/corridor segments (>0.82m); matches spheres/humans/boxes
    dyn_assoc_dist_m: float = 0.40   # Max frame-to-frame jump at 10 Hz (up to 4 m/s)
    dyn_vel_alpha: float = 0.50      # EMA velocity smoothing
    dyn_speed_thresh: float = 0.30   # Speed (m/s) above which a cluster is treated as moving
    dyn_min_disp_m: float = 0.18     # Required net displacement from birth (rejects static viewpoint drift!)
    dyn_min_age: int = 3             # Require >= 3 scans (0.3s) before confirming moving obstacle
    dyn_track_ttl_s: float = 0.35
    dyn_max_speed: float = 2.5


@dataclass
class TrackedDynamicObstacle:
    """Online LiDAR-tracked moving obstacle (zero ground-truth metadata)."""
    track_id: int
    x: float
    y: float
    radius: float
    vx: float
    vy: float
    z_min: float
    z_max: float
    age: int
    last_t: float
    birth_x: float = 0.0
    birth_y: float = 0.0
    speed: float = 0.0


class SimLivoxMid360:
    """Physical MuJoCo raycast simulator for Unitree G1 head-mounted Livox Mid-360."""

    def __init__(
        self,
        model: mj.MjModel,
        torso_bid: int,
        cfg: LivoxMid360Config | None = None,
        seed: int = 42,
    ):
        self.model = model
        self.torso_bid = int(torso_bid)
        self.cfg = cfg or LivoxMid360Config()
        self.rng = np.random.default_rng(seed)

        self.nray = self.cfg.n_az * self.cfg.n_el
        self.az_base = np.linspace(0.0, 2.0 * math.pi, self.cfg.n_az, endpoint=False, dtype=np.float64)
        self.el_base = np.deg2rad(
            np.linspace(self.cfg.fov_v_min_deg, self.cfg.fov_v_max_deg, self.cfg.n_el, dtype=np.float64)
        )
        self.d_az = 2.0 * math.pi / self.cfg.n_az
        self.d_el = float(self.el_base[1] - self.el_base[0]) if self.cfg.n_el > 1 else 0.0

        # Raycast hits group 0 (solid env + floor) and group 3 (robot collision geoms -> real self-occlusion)
        # Visual-only markers (vis_goal_pad, vis_ring_*) MUST be in group 4 so LiDAR ignores them.
        self.geomgroup = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)
        self._geomid = np.empty((self.nray, 1), dtype=np.int32)
        self._dist = np.empty((self.nray, 1), dtype=np.float64)
        self.mount_local = np.array(self.cfg.mount_pos_torso, dtype=np.float64)
        self.scan_count = 0
        self.last_scan_ms = 0.0

    def scan(self, data: mj.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cast one 360 deg x 59 deg Livox Mid-360 scan from current physical torso pose.

        Returns:
            pts_world: (K, 3) float32 noisy 3D point cloud in world/odom frame
            sensor_pos_w: (3,) float32 LiDAR optical origin in world/odom frame
            sensor_rot_w: (3, 3) float32 LiDAR orientation matrix in world/odom frame
        """
        t0 = time.perf_counter()
        torso_pos = data.xpos[self.torso_bid].astype(np.float64)
        torso_rot = data.xmat[self.torso_bid].reshape(3, 3).astype(np.float64)
        sensor_pos = torso_pos + torso_rot @ self.mount_local

        # Non-repetitive Livox-style azimuth/elevation phase offset per scan
        if self.cfg.non_rep_jitter:
            az_off = float(self.rng.uniform(0.0, self.d_az))
            el_off = float(self.rng.uniform(-0.35 * self.d_el, 0.35 * self.d_el))
        else:
            az_off, el_off = 0.0, 0.0

        az = self.az_base + az_off
        el = np.clip(
            self.el_base + el_off,
            math.radians(self.cfg.fov_v_min_deg),
            math.radians(self.cfg.fov_v_max_deg),
        )
        AZ, EL = np.meshgrid(az, el)
        c_el = np.cos(EL)
        dirs_local = np.stack([c_el * np.cos(AZ), c_el * np.sin(AZ), np.sin(EL)], axis=-1).reshape(-1, 3)
        dirs_world = np.ascontiguousarray(dirs_local @ torso_rot.T, dtype=np.float64)

        mj.mj_multiRay(
            self.model,
            data,
            sensor_pos,
            dirs_world.ravel(),
            self.geomgroup,
            True,
            self.torso_bid,
            self._geomid,
            self._dist,
            None,
            self.nray,
            float(self.cfg.max_range),
        )

        d = self._dist.ravel()
        valid = (d >= self.cfg.min_range) & (d < self.cfg.max_range - 0.05)
        if self.cfg.dropout_prob > 0.0 and np.any(valid):
            keep = self.rng.random(self.nray) >= self.cfg.dropout_prob
            valid &= keep

        d_v = d[valid]
        dirs_v = dirs_world[valid]
        if self.cfg.range_noise_std > 0.0 and len(d_v) > 0:
            d_v = np.maximum(d_v + self.rng.normal(0.0, self.cfg.range_noise_std, size=len(d_v)), self.cfg.min_range)

        # Raw 3D point cloud in true world coordinates
        pts_w = sensor_pos[None, :] + dirs_v * d_v[:, None]

        # Optional FAST-LIO2 odometry drift/jitter (applied strictly to estimated world frame)
        est_pos = sensor_pos.copy()
        est_rot = torso_rot.copy()
        if self.cfg.odom_pos_std > 0.0 or self.cfg.odom_yaw_std > 0.0:
            dxy = self.rng.normal(0.0, self.cfg.odom_pos_std, size=2)
            dyaw = float(self.rng.normal(0.0, self.cfg.odom_yaw_std))
            cy, sy = math.cos(dyaw), math.sin(dyaw)
            Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            # Corrupt sensor-to-odom transform consistently (point cloud rotated/shifted with odom error)
            pts_rel = pts_w - sensor_pos[None, :]
            est_pos[0] += dxy[0]
            est_pos[1] += dxy[1]
            pts_w = est_pos[None, :] + pts_rel @ Rz.T
            est_rot = Rz @ torso_rot

        self.scan_count += 1
        self.last_scan_ms = (time.perf_counter() - t0) * 1000.0
        return pts_w.astype(np.float32), est_pos.astype(np.float32), est_rot.astype(np.float32)


class LidarLocalMap:
    """Real-time robo-centric local ESDF + overhead height map + dynamic obstacle tracker.

    Consumes ONLY raw 3D point clouds and robot kinematics (no ground-truth obstacles).
    """

    def __init__(self, cfg: LocalMapConfig | None = None):
        self.cfg = cfg or LocalMapConfig()
        self.n_xy = int(round(self.cfg.grid_size_m / self.cfg.res_xy))
        self.half_m = 0.5 * self.n_xy * self.cfg.res_xy
        self.inv_res = 1.0 / self.cfg.res_xy

        # Grid origin (world x0, y0 of cell [0, 0]), snapped to multiples of res_xy
        self.origin_ix = 0
        self.origin_iy = 0
        self.origin_x = -self.half_m
        self.origin_y = -self.half_m
        self._initialized = False

        # Persistent 2D layers (indexed as [ix, iy])
        self.body_last_t = np.full((self.n_xy, self.n_xy), -999.0, dtype=np.float32)
        self.body_hits = np.zeros((self.n_xy, self.n_xy), dtype=np.uint8)
        self.ceil_last_t = np.full((self.n_xy, self.n_xy), -999.0, dtype=np.float32)
        self.ceil_z_raw = np.full((self.n_xy, self.n_xy), 10.0, dtype=np.float32)

        # Derived query maps (recomputed on every scan in < 0.5 ms)
        self.body_occ = np.zeros((self.n_xy, self.n_xy), dtype=bool)
        self.esdf_static = np.full((self.n_xy, self.n_xy), 4.0, dtype=np.float32)
        self.ceil_z_inner = np.full((self.n_xy, self.n_xy), 10.0, dtype=np.float32)
        self.ceil_z_outer = np.full((self.n_xy, self.n_xy), 10.0, dtype=np.float32)
        self.has_ceiling = False

        # Dynamic cluster tracks (all tracks + active fast-moving tracks)
        self._tracks: dict[int, TrackedDynamicObstacle] = {}
        self._next_tid = 1
        self.dynamic_obstacles: list[TrackedDynamicObstacle] = []
        self._prev_steer_ang: float | None = None

        # Cached visualization points from latest scan
        self.last_pts_ground = np.zeros((0, 3), dtype=np.float32)
        self.last_pts_body = np.zeros((0, 3), dtype=np.float32)
        self.last_pts_ceil = np.zeros((0, 3), dtype=np.float32)
        self.last_pts_dynamic = np.zeros((0, 3), dtype=np.float32)
        self.last_update_ms = 0.0
        self.last_t = 0.0

        # Precompute separable filter half-widths (cells) for fast O(N) ceiling dilation
        self._r_in_cells = max(1, int(round(self.cfg.ceil_dilate_m * self.inv_res)))
        self._r_out_cells = max(self._r_in_cells + 1, int(round(self.cfg.ceil_ramp_dilate_m * self.inv_res)))

    @staticmethod
    def _separable_min_filter(arr: np.ndarray, radius_cells: int) -> np.ndarray:
        k = 2 * radius_cells + 1
        tmp = ndi.minimum_filter1d(arr, size=k, axis=0, mode="constant", cval=10.0)
        return ndi.minimum_filter1d(tmp, size=k, axis=1, mode="constant", cval=10.0)

    def reset(self, char_xy: np.ndarray) -> None:
        self._initialized = False
        self.body_last_t.fill(-999.0)
        self.body_hits.fill(0)
        self.ceil_last_t.fill(-999.0)
        self.ceil_z_raw.fill(10.0)
        self.body_occ.fill(False)
        self.esdf_static.fill(4.0)
        self.ceil_z_inner.fill(10.0)
        self.ceil_z_outer.fill(10.0)
        self.has_ceiling = False
        self._tracks.clear()
        self._next_tid = 1
        self.dynamic_obstacles = []
        self._prev_steer_ang = None
        self._recenter(char_xy)

    def _recenter(self, char_xy: np.ndarray) -> None:
        """Shift rolling 2D maps by integer grid cells to stay centered on robot."""
        new_ix = int(math.floor((float(char_xy[0]) - self.half_m) * self.inv_res))
        new_iy = int(math.floor((float(char_xy[1]) - self.half_m) * self.inv_res))
        if not self._initialized:
            self.origin_ix = new_ix
            self.origin_iy = new_iy
            self.origin_x = new_ix * self.cfg.res_xy
            self.origin_y = new_iy * self.cfg.res_xy
            self._initialized = True
            return

        dx = new_ix - self.origin_ix
        dy = new_iy - self.origin_iy
        if dx == 0 and dy == 0:
            return

        n = self.n_xy

        def shift_arr(arr: np.ndarray, fill_val: float | int) -> np.ndarray:
            out = np.full_like(arr, fill_val)
            if abs(dx) >= n or abs(dy) >= n:
                return out
            sx0, sx1 = max(0, dx), min(n, n + dx)
            sy0, sy1 = max(0, dy), min(n, n + dy)
            dx0, dx1 = max(0, -dx), min(n, n - dx)
            dy0, dy1 = max(0, -dy), min(n, n - dy)
            out[dx0:dx1, dy0:dy1] = arr[sx0:sx1, sy0:sy1]
            return out

        self.body_last_t = shift_arr(self.body_last_t, -999.0)
        self.body_hits = shift_arr(self.body_hits, 0)
        self.ceil_last_t = shift_arr(self.ceil_last_t, -999.0)
        self.ceil_z_raw = shift_arr(self.ceil_z_raw, 10.0)
        self.origin_ix = new_ix
        self.origin_iy = new_iy
        self.origin_x = new_ix * self.cfg.res_xy
        self.origin_y = new_iy * self.cfg.res_xy

    def _self_body_mask(
        self,
        pts_w: np.ndarray,
        robot_geom_pos: np.ndarray,
        robot_geom_rad: np.ndarray,
        char_xy: np.ndarray,
        z_head: float,
    ) -> np.ndarray:
        """Return boolean mask of external points via robot's own FK collision link envelopes."""
        if len(pts_w) == 0:
            return np.zeros(0, dtype=bool)
        # Fast coarse XY prefilter: only check points within 0.85m of pelvis
        dx0 = pts_w[:, 0] - float(char_xy[0])
        dy0 = pts_w[:, 1] - float(char_xy[1])
        near = (dx0 * dx0 + dy0 * dy0) < (0.85 * 0.85)
        keep = np.ones(len(pts_w), dtype=bool)
        if not np.any(near):
            return keep

        near_idx = np.nonzero(near)[0]
        p_near = pts_w[near_idx]  # (K, 3)
        # Vectorized distance to each of the robot's own FK collision geoms (from URDF + encoders)
        diff = p_near[:, None, :] - robot_geom_pos[None, :, :]  # (K, G, 3)
        d2 = np.sum(diff * diff, axis=-1)  # (K, G)
        r_thresh = robot_geom_rad[None, :] + self.cfg.self_filter_margin
        is_self = np.any(d2 < (r_thresh * r_thresh), axis=1)
        # Tight central torso/head core up to z_head + 0.04m (never clips beams above head!)
        r_cyl2 = (p_near[:, 0] - char_xy[0]) ** 2 + (p_near[:, 1] - char_xy[1]) ** 2
        is_self |= (r_cyl2 < (0.18 * 0.18)) & (p_near[:, 2] < z_head + 0.04)
        keep[near_idx[is_self]] = False
        return keep

    def _update_dynamic_tracks(
        self,
        body_scan_mask: np.ndarray,
        pts_body: np.ndarray,
        sensor_pos_w: np.ndarray,
        t_sim: float,
    ) -> np.ndarray:
        """Cluster current-scan body points, track moving objects, and return dynamic-cell mask."""
        cfg = self.cfg
        n = self.n_xy
        dyn_cell_mask = np.zeros((n, n), dtype=bool)

        # Dilate 1 cell (4 cm) before connected components so noisy scan rings merge cleanly
        dil = ndi.binary_dilation(body_scan_mask, iterations=1)
        labeled, n_comp = ndi.label(dil)

        clusters = []
        if n_comp > 0 and len(pts_body) > 0:
            # Map each body point to its cluster ID
            pix = np.floor((pts_body[:, 0] - self.origin_x) * self.inv_res).astype(np.int32)
            piy = np.floor((pts_body[:, 1] - self.origin_y) * self.inv_res).astype(np.int32)
            inb = (pix >= 0) & (pix < n) & (piy >= 0) & (piy < n)
            pix, piy, pb = pix[inb], piy[inb], pts_body[inb]
            pt_labels = labeled[pix, piy]

            for cid in range(1, n_comp + 1):
                pmask = pt_labels == cid
                n_pts = int(np.sum(pmask))
                if n_pts < cfg.dyn_min_cells:
                    continue
                cpts = pb[pmask]
                xmin, xmax = float(cpts[:, 0].min()), float(cpts[:, 0].max())
                ymin, ymax = float(cpts[:, 1].min()), float(cpts[:, 1].max())
                zmin, zmax = float(cpts[:, 2].min()), float(cpts[:, 2].max())
                wx, wy = xmax - xmin, ymax - ymin
                max_ext = max(wx, wy)
                if max_ext > cfg.dyn_max_extent_m:
                    continue  # Large wall / corridor structure -> static

                # Front-surface centroid + geometric back-projection along sensor ray
                # (LiDAR only sees front ~120 deg arc of a sphere/cylinder; visible chord is ~1.45*R)
                fx = float(np.mean(cpts[:, 0]))
                fy = float(np.mean(cpts[:, 1]))
                r_est = float(np.clip(0.68 * max_ext + 0.04, 0.18, 0.42))
                rx = fx - float(sensor_pos_w[0])
                ry = fy - float(sensor_pos_w[1])
                rn = max(math.hypot(rx, ry), 1e-4)
                cx = fx + 0.50 * r_est * (rx / rn)
                cy = fy + 0.50 * r_est * (ry / rn)
                clusters.append((cid, cx, cy, r_est, zmin, zmax, n_pts))

        # Greedy nearest-neighbor association to existing tracks
        matched_tids: set[int] = set()
        dyn_cids: set[int] = set()
        for cid, cx, cy, r_est, zmin, zmax, _ in clusters:
            best_tid = -1
            best_d = cfg.dyn_assoc_dist_m
            for tid, tr in self._tracks.items():
                if tid in matched_tids:
                    continue
                dt = max(t_sim - tr.last_t, 1e-3)
                # Predict previous track forward using its current velocity
                pred_x = tr.x + tr.vx * dt
                pred_y = tr.y + tr.vy * dt
                d_pred = math.hypot(cx - pred_x, cy - pred_y)
                d_raw = math.hypot(cx - tr.x, cy - tr.y)
                d_use = min(d_pred, d_raw)
                if d_use < best_d:
                    best_d = d_use
                    best_tid = tid

            if best_tid >= 0:
                tr = self._tracks[best_tid]
                dt = max(t_sim - tr.last_t, 0.02)
                raw_vx = (cx - tr.x) / dt
                raw_vy = (cy - tr.y) / dt
                spd_raw = math.hypot(raw_vx, raw_vy)
                if spd_raw > cfg.dyn_max_speed:
                    scale = cfg.dyn_max_speed / spd_raw
                    raw_vx *= scale
                    raw_vy *= scale
                a = cfg.dyn_vel_alpha if tr.age >= 1 else 0.8
                tr.vx = (1.0 - a) * tr.vx + a * raw_vx
                tr.vy = (1.0 - a) * tr.vy + a * raw_vy
                tr.x = cx
                tr.y = cy
                # Conservative radius update: prevent sparse elevation slicing from shrinking radius
                tr.radius = max(0.75 * tr.radius + 0.25 * r_est, 0.85 * tr.radius)
                tr.z_min = min(tr.z_min, zmin)
                tr.z_max = max(tr.z_max, zmax)
                tr.age += 1
                tr.last_t = t_sim
                tr.speed = math.hypot(tr.vx, tr.vy)
                disp = math.hypot(tr.x - tr.birth_x, tr.y - tr.birth_y)
                matched_tids.add(best_tid)
                if tr.age >= cfg.dyn_min_age and tr.speed >= cfg.dyn_speed_thresh and disp >= cfg.dyn_min_disp_m:
                    dyn_cids.add(cid)
            else:
                tid = self._next_tid
                self._next_tid += 1
                self._tracks[tid] = TrackedDynamicObstacle(
                    track_id=tid, x=cx, y=cy, radius=r_est,
                    vx=0.0, vy=0.0, z_min=zmin, z_max=zmax, age=1, last_t=t_sim,
                    birth_x=cx, birth_y=cy, speed=0.0,
                )
                matched_tids.add(tid)

        # Prune stale tracks & publish confirmed dynamic obstacles
        stale = [tid for tid, tr in self._tracks.items() if (t_sim - tr.last_t) > cfg.dyn_track_ttl_s]
        for tid in stale:
            del self._tracks[tid]

        self.dynamic_obstacles = [
            tr for tr in self._tracks.values()
            if tr.age >= cfg.dyn_min_age
            and tr.speed >= cfg.dyn_speed_thresh
            and math.hypot(tr.x - tr.birth_x, tr.y - tr.birth_y) >= cfg.dyn_min_disp_m
        ]

        if dyn_cids:
            for cid in dyn_cids:
                dyn_cell_mask |= (labeled == cid)
            # Also store dynamic points for 3D visualization
            if len(pts_body) > 0:
                pix = np.floor((pts_body[:, 0] - self.origin_x) * self.inv_res).astype(np.int32)
                piy = np.floor((pts_body[:, 1] - self.origin_y) * self.inv_res).astype(np.int32)
                inb = (pix >= 0) & (pix < n) & (piy >= 0) & (piy < n)
                dm = np.zeros(len(pts_body), dtype=bool)
                dm[inb] = dyn_cell_mask[pix[inb], piy[inb]]
                self.last_pts_dynamic = pts_body[dm]
            else:
                self.last_pts_dynamic = np.zeros((0, 3), dtype=np.float32)
        else:
            self.last_pts_dynamic = np.zeros((0, 3), dtype=np.float32)

        return dyn_cell_mask

    def update(
        self,
        pts_w: np.ndarray,
        sensor_pos_w: np.ndarray,
        robot_geom_pos: np.ndarray,
        robot_geom_rad: np.ndarray,
        char_xy: np.ndarray,
        ground_z: float,
        z_head: float,
        t_sim: float,
    ) -> None:
        """Ingest one raw LiDAR scan and update static ESDF, ceiling map, and dynamic tracks."""
        t0 = time.perf_counter()
        cfg = self.cfg
        self.last_t = t_sim
        self._recenter(char_xy)

        # 1. Kinematic FK self-body filter (zero ground-truth cheating)
        ext_mask = self._self_body_mask(pts_w, robot_geom_pos, robot_geom_rad, char_xy, z_head)
        pts_ext = pts_w[ext_mask]

        if len(pts_ext) == 0:
            self.last_pts_ground = np.zeros((0, 3), dtype=np.float32)
            self.last_pts_body = np.zeros((0, 3), dtype=np.float32)
            self.last_pts_ceil = np.zeros((0, 3), dtype=np.float32)
            self.last_pts_dynamic = np.zeros((0, 3), dtype=np.float32)
            self.last_update_ms = (time.perf_counter() - t0) * 1000.0
            return

        # 2. Height-band segmentation relative to estimated ground_z
        z_rel = pts_ext[:, 2] - float(ground_z)
        m_ground = z_rel < cfg.z_min
        m_body = (z_rel >= cfg.z_min) & (z_rel < cfg.z_body_max)
        m_ceil = (z_rel >= cfg.z_body_max) & (z_rel <= cfg.z_ceil_max)

        pts_ground = pts_ext[m_ground]
        pts_body = pts_ext[m_body]
        pts_ceil = pts_ext[m_ceil]

        self.last_pts_ground = pts_ground
        self.last_pts_body = pts_body
        self.last_pts_ceil = pts_ceil

        n = self.n_xy
        # 3. Polar free-space visibility clearing on body layer (removes ghost trails of moving obstacles!)
        # For every azimuth sector, compute the closest body hit range in THIS scan
        nb = cfg.n_vis_bins
        sector_r_min = np.full(nb, 4.2, dtype=np.float32)
        if len(pts_body) > 0:
            dx_b = pts_body[:, 0] - float(sensor_pos_w[0])
            dy_b = pts_body[:, 1] - float(sensor_pos_w[1])
            rb = np.hypot(dx_b, dy_b)
            ab = np.mod(np.arctan2(dy_b, dx_b), 2.0 * math.pi)
            bins_b = np.minimum((ab * (nb / (2.0 * math.pi))).astype(np.int32), nb - 1)
            np.minimum.at(sector_r_min, bins_b, rb)

        # Clear any previously occupied body cell strictly in front of current scan hit along its ray
        active_ix, active_iy = np.nonzero(self.body_hits > 0)
        if len(active_ix) > 0:
            wx = self.origin_x + (active_ix + 0.5) * cfg.res_xy
            wy = self.origin_y + (active_iy + 0.5) * cfg.res_xy
            dx_c = wx - float(sensor_pos_w[0])
            dy_c = wy - float(sensor_pos_w[1])
            rc = np.hypot(dx_c, dy_c)
            ac = np.mod(np.arctan2(dy_c, dx_c), 2.0 * math.pi)
            bins_c = np.minimum((ac * (nb / (2.0 * math.pi))).astype(np.int32), nb - 1)
            # Only clear within reliable downward-visible range (> 0.65m and < 4.0m)
            seen_free = (rc > 0.45) & (rc < sector_r_min[bins_c] - cfg.vis_clear_margin)
            expired = (t_sim - self.body_last_t[active_ix, active_iy]) > cfg.body_ttl_s
            to_clear = seen_free | expired
            if np.any(to_clear):
                cx_cl = active_ix[to_clear]
                cy_cl = active_iy[to_clear]
                self.body_hits[cx_cl, cy_cl] = 0
                self.body_last_t[cx_cl, cy_cl] = -999.0

        # 4. Rasterize current scan body hits & run dynamic cluster tracker
        body_scan_mask = np.zeros((n, n), dtype=bool)
        if len(pts_body) > 0:
            ix = np.floor((pts_body[:, 0] - self.origin_x) * self.inv_res).astype(np.int32)
            iy = np.floor((pts_body[:, 1] - self.origin_y) * self.inv_res).astype(np.int32)
            inb = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
            ix, iy = ix[inb], iy[inb]
            body_scan_mask[ix, iy] = True

        dyn_cell_mask = self._update_dynamic_tracks(body_scan_mask, pts_body, sensor_pos_w, t_sim)

        # Accumulate static body cells (instant registration, dynamic clusters excluded)
        dyn_clear = ndi.binary_dilation(dyn_cell_mask, iterations=2) if np.any(dyn_cell_mask) else dyn_cell_mask
        static_scan = body_scan_mask & (~dyn_clear)
        if np.any(static_scan):
            self.body_hits[static_scan] = np.minimum(self.body_hits[static_scan] + 2, 8)
            self.body_last_t[static_scan] = t_sim
        # Immediately erase any stale body memory underneath confirmed dynamic clusters
        if np.any(dyn_clear):
            self.body_hits[dyn_clear] = 0
            self.body_last_t[dyn_clear] = -999.0

        # Remove single isolated noise pixels via fast 3x3 neighbor check
        raw_occ = self.body_hits >= 2
        if np.any(raw_occ):
            nbr_count = ndi.convolve(raw_occ.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), mode="constant")
            surface_occ = raw_occ & (nbr_count >= 2)
        else:
            surface_occ = np.zeros((n, n), dtype=bool)

        # Incidence-weighted ray-shadow back-fill:
        # For a convex cylinder/pillar of diameter D, exact chord depth behind a hit at
        # incidence angle alpha is D * cos(alpha). Using cos(alpha) from polar radial slope
        # dr/(r*dtheta) solidly fills pillar/wall interiors with ZERO oversized side wings!
        self.body_occ = surface_occ.copy()
        if np.any(surface_occ):
            d_theta = 2.0 * math.pi / nb
            # Compute circular neighbor radial slopes on sector_r_min
            r_prev = np.roll(sector_r_min, 1)
            r_next = np.roll(sector_r_min, -1)
            # Use min one-sided slope so sharp jump at one edge still suppresses tangent wing
            dr_l = np.abs(sector_r_min - r_prev)
            dr_r = np.abs(r_next - sector_r_min)
            # At a silhouette edge, one side jumps sharply (max slope is huge)
            dr_edge = np.maximum(dr_l, dr_r)
            tan_alpha = dr_edge / np.maximum(sector_r_min * d_theta, 0.02)
            cos_alpha = 1.0 / np.sqrt(1.0 + tan_alpha * tan_alpha)
            # Max interior fill depth = 0.44m at normal incidence (alpha=0), tapers cleanly to 0 at edges
            bin_depth = 0.44 * cos_alpha

            six, siy = np.nonzero(surface_occ)
            wx = self.origin_x + (six + 0.5) * cfg.res_xy
            wy = self.origin_y + (siy + 0.5) * cfg.res_xy
            rx = wx - float(sensor_pos_w[0])
            ry = wy - float(sensor_pos_w[1])
            rn = np.maximum(np.hypot(rx, ry), 1e-4)
            ux, uy = rx / rn, ry / rn
            ang = np.mod(np.arctan2(ry, rx), 2.0 * math.pi)
            sbins = np.minimum((ang * (nb / (2.0 * math.pi))).astype(np.int32), nb - 1)
            max_d = bin_depth[sbins]
            for step_d in (0.06, 0.12, 0.18, 0.24, 0.30, 0.36, 0.42):
                m = max_d >= step_d
                if not np.any(m):
                    continue
                bx = np.floor((wx[m] + step_d * ux[m] - self.origin_x) * self.inv_res).astype(np.int32)
                by = np.floor((wy[m] + step_d * uy[m] - self.origin_y) * self.inv_res).astype(np.int32)
                inb = (bx >= 0) & (bx < n) & (by >= 0) & (by < n)
                if np.any(inb):
                    self.body_occ[bx[inb], by[inb]] = True
            if np.any(dyn_clear):
                self.body_occ[dyn_clear] = False

        # 5. Compute exact 2D Euclidean Signed Distance Field (static obstacles)
        if np.any(self.body_occ):
            d_out = ndi.distance_transform_edt(~self.body_occ).astype(np.float32) * cfg.res_xy
            d_in = ndi.distance_transform_edt(self.body_occ).astype(np.float32) * cfg.res_xy
            self.esdf_static = d_out - d_in
        else:
            self.esdf_static.fill(4.0)

        # 6. Update overhead ceiling height layer (persistent across Mid-360 vertical blind cone!)
        expired_ceil = (t_sim - self.ceil_last_t) > cfg.ceil_ttl_s
        if np.any(expired_ceil):
            self.ceil_z_raw[expired_ceil] = 10.0
            self.ceil_last_t[expired_ceil] = -999.0

        # Strictly reject points above solid vertical walls/pillars/dynamic objects!
        if len(pts_ceil) > 0:
            ix = np.floor((pts_ceil[:, 0] - self.origin_x) * self.inv_res).astype(np.int32)
            iy = np.floor((pts_ceil[:, 1] - self.origin_y) * self.inv_res).astype(np.int32)
            zc = pts_ceil[:, 2] - float(ground_z)
            inb = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
            ix, iy, zc = ix[inb], iy[inb], zc[inb]
            pts_c_inb = pts_ceil[inb]
            # Only points genuinely clear of vertical walls/pillars (esdf_static >= ceil_wall_excl_m)
            # AND outside confirmed dynamic objects are true walkable-under overhangs!
            keep_c = self.esdf_static[ix, iy] >= cfg.ceil_wall_excl_m
            if np.any(dyn_clear):
                keep_c &= (~dyn_clear[ix, iy])
            ix, iy, zc = ix[keep_c], iy[keep_c], zc[keep_c]
            self.last_pts_ceil = pts_c_inb[keep_c]
            if len(ix) > 0:
                np.minimum.at(self.ceil_z_raw, (ix, iy), zc)
                self.ceil_last_t[ix, iy] = t_sim
        else:
            self.last_pts_ceil = np.zeros((0, 3), dtype=np.float32)

        # Also clean ceiling cells that fall within wall exclusion margin OR inside/near moving objects
        # (prevents top cap of a moving ball or person from leaving a stray ceiling shadow!)
        wall_margin_mask = self.esdf_static < cfg.ceil_wall_excl_m
        if np.any(body_scan_mask):
            wall_margin_mask |= ndi.binary_dilation(body_scan_mask, iterations=4)
        if np.any(dyn_clear):
            wall_margin_mask |= ndi.binary_dilation(dyn_clear, iterations=5)
        if np.any(wall_margin_mask):
            self.ceil_z_raw[wall_margin_mask] = 10.0
            self.ceil_last_t[wall_margin_mask] = -999.0

        # Precompute fast separable dilated headroom maps for O(1) ellipse lookup (~0.2 ms!)
        self.has_ceiling = bool(np.any(self.ceil_z_raw < 9.0))
        if self.has_ceiling:
            c_valid = self.ceil_z_raw < 9.0
            c_nbr = ndi.convolve(c_valid.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), mode="constant")
            c_clean = np.where(c_valid & (c_nbr >= 2), self.ceil_z_raw, 10.0).astype(np.float32)
            self.has_ceiling = bool(np.any(c_clean < 9.0))
            if self.has_ceiling:
                self.ceil_z_inner = self._separable_min_filter(c_clean, self._r_in_cells)
                self.ceil_z_outer = self._separable_min_filter(c_clean, self._r_out_cells)
            else:
                self.ceil_z_inner.fill(10.0)
                self.ceil_z_outer.fill(10.0)
        else:
            self.ceil_z_inner.fill(10.0)
            self.ceil_z_outer.fill(10.0)

        self.last_update_ms = (time.perf_counter() - t0) * 1000.0

    def query_esdf_nearest(self, wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        """Ultra-fast O(1) nearest-cell lookup into static 2D ESDF (for coarse search stage)."""
        ix = np.floor((wx - self.origin_x) * self.inv_res).astype(np.int32)
        iy = np.floor((wy - self.origin_y) * self.inv_res).astype(np.int32)
        n = self.n_xy
        inb = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        out = np.full(wx.shape, 4.0, dtype=np.float32)
        if np.any(inb):
            out[inb] = self.esdf_static[ix[inb], iy[inb]]
        return out

    def query_esdf_bilinear(self, wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        """Vectorized O(1) bilinear lookup into static 2D ESDF (out-of-bounds -> 4.0 m)."""
        fx = (wx - self.origin_x) * self.inv_res - 0.5
        fy = (wy - self.origin_y) * self.inv_res - 0.5
        n = self.n_xy
        inb = (fx >= 0.0) & (fx < n - 1.001) & (fy >= 0.0) & (fy < n - 1.001)
        out = np.full(wx.shape, 4.0, dtype=np.float32)
        if not np.any(inb):
            return out
        fxi = fx[inb]
        fyi = fy[inb]
        x0 = np.floor(fxi).astype(np.int32)
        y0 = np.floor(fyi).astype(np.int32)
        tx = (fxi - x0).astype(np.float32)
        ty = (fyi - y0).astype(np.float32)
        g = self.esdf_static
        v00 = g[x0, y0]
        v10 = g[x0 + 1, y0]
        v01 = g[x0, y0 + 1]
        v11 = g[x0 + 1, y0 + 1]
        out[inb] = (1.0 - tx) * ((1.0 - ty) * v00 + ty * v01) + tx * ((1.0 - ty) * v10 + ty * v11)
        return out

    def query_ceiling(self, wx: np.ndarray, wy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized O(1) lookup of inner (footprint) and outer (approach ramp) ceiling height."""
        ix = np.floor((wx - self.origin_x) * self.inv_res).astype(np.int32)
        iy = np.floor((wy - self.origin_y) * self.inv_res).astype(np.int32)
        n = self.n_xy
        inb = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        z_in = np.full(wx.shape, 10.0, dtype=np.float32)
        z_out = np.full(wx.shape, 10.0, dtype=np.float32)
        if np.any(inb):
            z_in[inb] = self.ceil_z_inner[ix[inb], iy[inb]]
            z_out[inb] = self.ceil_z_outer[ix[inb], iy[inb]]
        return z_in, z_out

    def nearest_obstacle_dist(self, char_xy: np.ndarray) -> float:
        """Distance from robot center to nearest perceived static or dynamic body obstacle."""
        d_stat = float(self.query_esdf_bilinear(
            np.array([char_xy[0]], dtype=np.float32),
            np.array([char_xy[1]], dtype=np.float32),
        )[0])
        d_min = d_stat
        for tr in self.dynamic_obstacles:
            d_min = min(d_min, math.hypot(tr.x - float(char_xy[0]), tr.y - float(char_xy[1])) - tr.radius)
        return d_min

    def steer_goal_target(
        self,
        char_xy: np.ndarray,
        goal_xy: np.ndarray,
        speed: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """ESDF-guided local waypoint steering (prevents head-on pillar deadlocks using ONLY LiDAR ESDF)."""
        dts = np.array([0.34, 0.66, 1.00], dtype=np.float32)
        delta = goal_xy - char_xy
        dist = float(np.linalg.norm(delta))
        if speed < 0.05 or dist < 0.25:
            g = delta / max(dist, 1e-6) if dist > 0.05 else np.array([1.0, 0.0], dtype=np.float32)
            eff_spd = speed * min(1.0, dist / 0.8) if dist < 0.8 else speed
            return (
                (char_xy[None, :] + (dts[:, None] * eff_spd) * g[None, :]).astype(np.float32),
                np.repeat(g[None, :], 3, axis=0).astype(np.float32),
            )

        goal_ang = math.atan2(float(delta[1]), float(delta[0]))
        # Sample 17 candidate headings in [-64 deg, +64 deg] around goal direction
        offsets = np.deg2rad(np.linspace(-64.0, 64.0, 17, dtype=np.float32))
        cands = goal_ang + offsets  # (17,)
        max_look = min(1.55, dist)
        radii = np.linspace(0.32, max_look, 6, dtype=np.float32)  # (6,)
        wx = float(char_xy[0]) + np.cos(cands)[:, None] * radii[None, :]
        wy = float(char_xy[1]) + np.sin(cands)[:, None] * radii[None, :]
        esdf_rays = self.query_esdf_nearest(wx, wy)  # (17, 6)
        min_esdf = np.min(esdf_rays, axis=1)
        mean_esdf = np.mean(esdf_rays, axis=1)

        # Straight-ahead index is center (8); only deflect when straight line is blocked
        if float(min_esdf[8]) >= 0.44:
            best_ang = goal_ang
        else:
            prev_a = self._prev_steer_ang if self._prev_steer_ang is not None else goal_ang
            ang_diff_prev = np.abs(np.arctan2(np.sin(cands - prev_a), np.cos(cands - prev_a)))
            clearance_term = np.minimum(min_esdf, 0.65) + 0.15 * np.minimum(mean_esdf, 0.80)
            block_pen = 2.5 * np.maximum(0.36 - min_esdf, 0.0)
            scores = clearance_term - block_pen - 0.30 * np.abs(offsets) - 0.14 * ang_diff_prev
            best_ang = float(cands[int(np.argmax(scores))])

        if self._prev_steer_ang is None:
            self._prev_steer_ang = best_ang
        else:
            d_ang = math.atan2(math.sin(best_ang - self._prev_steer_ang), math.cos(best_ang - self._prev_steer_ang))
            self._prev_steer_ang = self._prev_steer_ang + 0.55 * d_ang

        g = np.array([math.cos(self._prev_steer_ang), math.sin(self._prev_steer_ang)], dtype=np.float32)
        eff_spd = speed * min(1.0, dist / 0.8) if dist < 0.8 else speed
        tpos = char_xy[None, :] + (dts[:, None] * eff_spd) * g[None, :]
        tdir = np.repeat(g[None, :], 3, axis=0)
        return tpos.astype(np.float32), tdir.astype(np.float32)

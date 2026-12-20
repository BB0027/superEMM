"""Batch render Simulated Livox Mid-360 LiDAR-EMM + SuperMimic HD videos,
Baseline vs. LiDAR-EMM side-by-side comparisons, and titled Showcase MP4.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_showcase import make_title_card
from sim_emm_supermimic import run_episode


def make_lidar_side_by_side(
    left_mp4: Path,
    right_mp4: Path,
    out_mp4: Path,
    header: str,
    subheader: str = "LEFT: Baseline Motion Matching (No Perception)   |   RIGHT: LiDAR EMM + SuperMimic (Mid-360 10Hz -> Online ESDF, Zero GT)",
    fps: int = 30,
) -> None:
    """Combine two 1280x720 videos side-by-side into a crisp 1280x720 comparison."""
    cap_l = cv2.VideoCapture(str(left_mp4))
    cap_r = cv2.VideoCapture(str(right_mp4))
    W, H = 1280, 720
    header_h = 68
    half_w = W // 2

    ff = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "bgr24",
        "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        str(out_mp4),
    ]
    proc = subprocess.Popen(ff, stdin=subprocess.PIPE)

    while True:
        ok_l, fl = cap_l.read()
        ok_r, fr = cap_r.read()
        if not ok_l or not ok_r:
            break
        canvas = np.full((H, W, 3), (26, 20, 17), dtype=np.uint8)
        cv2.putText(canvas, header, (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.76, (242, 246, 252), 2, cv2.LINE_AA)
        cv2.putText(canvas, subheader, (24, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (165, 195, 215), 1, cv2.LINE_AA)

        for idx, f in enumerate((fl, fr)):
            x0 = 2 if idx == 0 else half_w + 2
            view3d = f[:, :920]
            hud = f[:, 920:]
            v_res = cv2.resize(view3d, (636, 498), interpolation=cv2.INTER_AREA)
            canvas[header_h : header_h + 498, x0 : x0 + 636] = v_res
            radar_crop = hud[82:410, 16:344]
            radar_small = cv2.resize(radar_crop, (150, 150), interpolation=cv2.INTER_AREA)
            metrics_crop = hud[404:608, 10:350]
            metrics_res = cv2.resize(metrics_crop, (480, 150), interpolation=cv2.INTER_AREA)
            by0 = header_h + 500
            canvas[by0 : by0 + 150, x0 + 2 : x0 + 152] = radar_small
            canvas[by0 : by0 + 150, x0 + 156 : x0 + 636] = metrics_res

        cv2.line(canvas, (half_w, header_h), (half_w, H), (80, 88, 105), 2)
        proc.stdin.write(canvas.tobytes())

    cap_l.release()
    cap_r.release()
    proc.stdin.close()
    proc.wait()


def _worker_run(args):
    sid, actor, out, enable_env, perception, opos, oyaw, no_render = args
    return run_episode(
        scenario_id=sid,
        actor_ckpt=Path(actor),
        out_mp4=Path(out) if out else None,
        enable_env=enable_env,
        device="cpu",
        perception=perception,
        odom_pos_std=opos,
        odom_yaw_std=oyaw,
        no_render=no_render,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--actor", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--baseline-dir", type=Path, default=None, help="Existing dir with 01a..04a baseline MP4s to reuse")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Render 4 full-duration LiDAR-EMM HD episodes in parallel (+ baseline if not reused)
    render_jobs = [
        ("slalom", str(args.actor), str(out_dir / "01c_slalom_lidar.mp4"), True, "lidar", 0.0, 0.0, False),
        ("corridor", str(args.actor), str(out_dir / "02c_corridor_lidar.mp4"), True, "lidar", 0.0, 0.0, False),
        ("dynamic_dodge", str(args.actor), str(out_dir / "03c_dynamic_lidar.mp4"), True, "lidar", 0.0, 0.0, False),
        ("low_beam", str(args.actor), str(out_dir / "04c_low_beam_lidar.mp4"), True, "lidar", 0.0, 0.0, False),
    ]
    base_files = {
        "slalom": "01a_slalom_baseline.mp4",
        "corridor": "02a_corridor_baseline.mp4",
        "dynamic_dodge": "03a_dynamic_baseline.mp4",
        "low_beam": "04a_low_beam_baseline.mp4",
    }
    base_paths: dict[str, Path] = {}
    for sid, fn in base_files.items():
        if args.baseline_dir is not None and (args.baseline_dir / fn).exists():
            base_paths[sid] = args.baseline_dir / fn
        else:
            p = out_dir / fn
            base_paths[sid] = p
            render_jobs.append((sid, str(args.actor), str(p), False, "gt", 0.0, 0.0, False))

    # Also run 4 headless FAST-LIO2 odometry noise stress tests (1.0 cm pos, 0.5 deg yaw) for benchmark table
    stress_jobs = [
        ("slalom", str(args.actor), None, True, "lidar", 0.01, 0.008, True),
        ("corridor", str(args.actor), None, True, "lidar", 0.01, 0.008, True),
        ("dynamic_dodge", str(args.actor), None, True, "lidar", 0.01, 0.008, True),
        ("low_beam", str(args.actor), None, True, "lidar", 0.01, 0.008, True),
    ]

    with ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker_run, render_jobs + stress_jobs))

    (out_dir / "lidar_metrics.json").write_text(json.dumps(results, indent=2))
    print("\n=== ALL LIDAR BENCHMARK METRICS ===")
    for r in results:
        print(json.dumps(r))

    # 2. Build Side-by-Side Comparison MP4s (Baseline MM vs. Simulated Mid-360 LiDAR EMM)
    make_lidar_side_by_side(
        base_paths["slalom"],
        out_dir / "01c_slalom_lidar.mp4",
        out_dir / "cmp_lidar_01_slalom.mp4",
        "Scenario 1: Pillar Slalom — Simulated Mid-360 LiDAR EMM (Zero GT)",
    )
    make_lidar_side_by_side(
        base_paths["corridor"],
        out_dir / "02c_corridor_lidar.mp4",
        out_dir / "cmp_lidar_02_corridor.mp4",
        "Scenario 2: Narrow Corridor 1.12m — Simulated Mid-360 LiDAR EMM",
    )
    make_lidar_side_by_side(
        base_paths["dynamic_dodge"],
        out_dir / "03c_dynamic_lidar.mp4",
        out_dir / "cmp_lidar_03_dynamic_dodge.mp4",
        "Scenario 3: Dynamic Moving Obstacles — LiDAR Cluster Velocity Tracking",
    )
    make_lidar_side_by_side(
        base_paths["low_beam"],
        out_dir / "04c_low_beam_lidar.mp4",
        out_dir / "cmp_lidar_04_low_beam.mp4",
        "Scenario 4: Overhead Low Beam 1.10m — LiDAR Overhead Height Map + Crouch",
    )

    # 3. Extract 4 QA keyframes from full-view LiDAR videos for visual verification
    qa_dir = out_dir / "qa_frames"
    qa_dir.mkdir(exist_ok=True)
    qa_specs = [
        ("01c_slalom_lidar.mp4", "qa_01_slalom_lidar.png", 3.2),
        ("02c_corridor_lidar.mp4", "qa_02_corridor_lidar.png", 3.6),
        ("03c_dynamic_lidar.mp4", "qa_03_dynamic_lidar.png", 4.2),
        ("04c_low_beam_lidar.mp4", "qa_04_low_beam_lidar.png", 3.5),
    ]
    for fn, out_png, ts in qa_specs:
        cap = cv2.VideoCapture(str(out_dir / fn))
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
        ok, frame = cap.read()
        if ok:
            cv2.imwrite(str(qa_dir / out_png), frame)
        cap.release()

    # 4. Build Title Cards & Complete LiDAR Showcase MP4
    cards = out_dir / "_cards"
    cards.mkdir(exist_ok=True)
    make_title_card(
        cards / "c0_intro.mp4",
        "superEMM + Livox Mid-360 LiDAR",
        "Zero-GT Online LiDAR Perception -> EMM -> SuperMimic (Unitree G1)",
        [
            "Sensor: Head-mounted inverted Mid-360 (360x59 deg, 10 Hz, 1.5 cm noise, self-occlusion)",
            "Perception: FK self-filter -> 2.5D ESDF + Overhead Headroom + Dynamic Cluster Tracker (<5 ms)",
            "Control: EMM 6.25 Hz -> SuperMimic 50 Hz (proprio+h10, NO retraining!) -> MuJoCo 200 Hz",
        ],
        duration_s=3.0,
    )
    make_title_card(
        cards / "c1_slalom.mp4",
        "1. Pillar Slalom (LiDAR Only)",
        "Baseline MM vs. Mid-360 LiDAR EMM + SuperMimic",
        ["Straight forward command; 2D ESDF + incidence-weighted back-fill + local steering"],
        duration_s=2.0,
    )
    make_title_card(
        cards / "c2_corridor.mp4",
        "2. Narrow Corridor 1.12 m (LiDAR Only)",
        "Baseline MM vs. Mid-360 LiDAR EMM + SuperMimic",
        ["3-osculating-circle ellipse ESDF query threads dead-center through 1.12 m passage"],
        duration_s=2.0,
    )
    make_title_card(
        cards / "c3_dynamic.mp4",
        "3. Dynamic Moving Obstacles (LiDAR Only)",
        "Zero User Input — Online LiDAR Velocity Estimation",
        ["Polar visibility clearing prevents ghost trails; cluster tracker estimates (vx, vy) online"],
        duration_s=2.0,
    )
    make_title_card(
        cards / "c4_beam.mp4",
        "4. Overhead Low Beam 1.10 m (LiDAR Only)",
        "Height-Aware Crouching Across Mid-360 Vertical Blind Cone",
        ["Persistent overhead ceiling layer remembers beam above head while ducking (+7 deg FOV limit)"],
        duration_s=2.0,
    )

    seq = [
        cards / "c0_intro.mp4",
        cards / "c1_slalom.mp4",
        out_dir / "cmp_lidar_01_slalom.mp4",
        out_dir / "01c_slalom_lidar.mp4",
        cards / "c2_corridor.mp4",
        out_dir / "cmp_lidar_02_corridor.mp4",
        out_dir / "02c_corridor_lidar.mp4",
        cards / "c3_dynamic.mp4",
        out_dir / "cmp_lidar_03_dynamic_dodge.mp4",
        out_dir / "03c_dynamic_lidar.mp4",
        cards / "c4_beam.mp4",
        out_dir / "cmp_lidar_04_low_beam.mp4",
        out_dir / "04c_low_beam_lidar.mp4",
    ]
    concat_txt = cards / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p}'" for p in seq) + "\n")
    showcase = out_dir / "superEMM_lidar_showcase.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(showcase)],
        check=True,
    )
    print(f"[LIDAR SHOWCASE READY] {showcase} ({showcase.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

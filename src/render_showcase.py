"""Batch render all EMM + SuperMimic MVP physics scenarios, Side-by-Side comparison,
and final titled Showcase MP4.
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
from sim_emm_supermimic import run_episode


def make_title_card(out_mp4: Path, title: str, subtitle: str, bullets: list[str], duration_s: float = 2.5, width: int = 1280, height: int = 720, fps: int = 30) -> None:
    """Create a crisp dark-slate title card MP4."""
    img = np.full((height, width, 3), (30, 23, 19), dtype=np.uint8)
    # Accent gradient bar
    cv2.rectangle(img, (90, 210), (102, 470), (72, 218, 132), -1)
    cv2.putText(img, title, (132, 275), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (245, 248, 252), 3, cv2.LINE_AA)
    cv2.putText(img, subtitle, (132, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (130, 225, 175), 2, cv2.LINE_AA)
    y = 390
    for b in bullets:
        cv2.putText(img, f"-  {b}", (138, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (195, 208, 225), 1, cv2.LINE_AA)
        y += 38

    n_frames = int(round(duration_s * fps))
    ff = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "bgr24",
        "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        str(out_mp4),
    ]
    proc = subprocess.Popen(ff, stdin=subprocess.PIPE)
    for i in range(n_frames):
        # Smooth fade-in / fade-out
        alpha = min(1.0, i / 10.0, (n_frames - 1 - i) / 10.0)
        frame = (img.astype(np.float32) * alpha).astype(np.uint8)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()


def make_side_by_side(left_mp4: Path, right_mp4: Path, out_mp4: Path, header: str, fps: int = 30) -> None:
    """Combine two 1280x720 videos side-by-side into a crisp 1280x720 comparison (top header + two 640x360/640x540 cropped panels)."""
    cap_l = cv2.VideoCapture(str(left_mp4))
    cap_r = cv2.VideoCapture(str(right_mp4))
    W, H = 1280, 720
    header_h = 68
    panel_h = H - header_h  # 652
    half_w = W // 2         # 640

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
        # Header bar
        cv2.putText(canvas, header, (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (242, 246, 252), 2, cv2.LINE_AA)
        cv2.putText(canvas, "LEFT: Baseline Motion Matching + SuperMimic (No Env Penalty)   |   RIGHT: EMM + SuperMimic (2D Ellipse + Log-Barrier)",
                    (24, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (165, 185, 205), 1, cv2.LINE_AA)

        # Crop 3D view (left 920x720) + mini status from each, resize cleanly to 636x498 + bottom 150px radar/metrics
        # Simpler & super clean: take full 1280x720 and resize to 638x359 centered? No, 3D view would be small.
        # Best layout: crop 3D view (920x720) -> resize to (636, 498) on top, and stitch bottom metrics/radar cleanly!
        for idx, f in enumerate((fl, fr)):
            x0 = 2 if idx == 0 else half_w + 2
            view3d = f[:, :920]  # 720 x 920
            hud = f[:, 920:]     # 720 x 360
            # Resize 3D view keeping aspect ratio into 636 x 498
            v_res = cv2.resize(view3d, (636, 498), interpolation=cv2.INTER_AREA)
            canvas[header_h : header_h + 498, x0 : x0 + 636] = v_res
            # Bottom strip (154px tall): place radar thumbnail (150x150) on left + metrics readout (480x150) on right
            radar_crop = hud[82:410, 16:344]
            radar_small = cv2.resize(radar_crop, (150, 150), interpolation=cv2.INTER_AREA)
            metrics_crop = hud[404:596, 10:350]
            metrics_res = cv2.resize(metrics_crop, (480, 150), interpolation=cv2.INTER_AREA)
            by0 = header_h + 500
            canvas[by0 : by0 + 150, x0 + 2 : x0 + 152] = radar_small
            canvas[by0 : by0 + 150, x0 + 156 : x0 + 636] = metrics_res

        # Center divider
        cv2.line(canvas, (half_w, header_h), (half_w, H), (80, 88, 105), 2)
        proc.stdin.write(canvas.tobytes())

    cap_l.release()
    cap_r.release()
    proc.stdin.close()
    proc.wait()


def _worker_run(args):
    sid, actor, out, enable_env, dur = args
    return run_episode(sid, Path(actor), Path(out), enable_env=enable_env, device="cpu", duration_override=dur)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--actor", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fast", action="store_true", help="Short 5s dry-run for quick inspection")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    dur_override = 5.5 if args.fast else None

    jobs = [
        ("slalom", str(args.actor), str(out_dir / "01a_slalom_baseline.mp4"), False, dur_override),
        ("slalom", str(args.actor), str(out_dir / "01b_slalom_emm.mp4"), True, dur_override),
        ("corridor", str(args.actor), str(out_dir / "02a_corridor_baseline.mp4"), False, dur_override),
        ("corridor", str(args.actor), str(out_dir / "02b_corridor_emm.mp4"), True, dur_override),
        ("dynamic_dodge", str(args.actor), str(out_dir / "03a_dynamic_baseline.mp4"), False, dur_override),
        ("dynamic_dodge", str(args.actor), str(out_dir / "03b_dynamic_emm.mp4"), True, dur_override),
        ("low_beam", str(args.actor), str(out_dir / "04a_low_beam_baseline.mp4"), False, dur_override),
        ("low_beam", str(args.actor), str(out_dir / "04b_low_beam_emm.mp4"), True, dur_override),
    ]

    t0 = time.time()
    results = []
    # Run 4 workers in parallel on CPU (leaves GPU untouched!)
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_worker_run, jobs):
            results.append(res)

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print("\n=== ALL EPISODE METRICS ===")
    for r in results:
        print(json.dumps(r))

    # Build Side-by-Side comparisons
    make_side_by_side(
        out_dir / "01a_slalom_baseline.mp4",
        out_dir / "01b_slalom_emm.mp4",
        out_dir / "cmp_01_slalom_side_by_side.mp4",
        "Scenario 1: Pillar Slalom (Straight Forward Command Only)",
    )
    make_side_by_side(
        out_dir / "02a_corridor_baseline.mp4",
        out_dir / "02b_corridor_emm.mp4",
        out_dir / "cmp_02_corridor_side_by_side.mp4",
        "Scenario 2: Narrow Corridor 1.10m (Offset Straight Command)",
    )
    make_side_by_side(
        out_dir / "03a_dynamic_baseline.mp4",
        out_dir / "03b_dynamic_emm.mp4",
        out_dir / "cmp_03_dynamic_dodge_side_by_side.mp4",
        "Scenario 3: Dynamic Moving Obstacles (Zero User Input)",
    )
    make_side_by_side(
        out_dir / "04a_low_beam_baseline.mp4",
        out_dir / "04b_low_beam_emm.mp4",
        out_dir / "cmp_04_low_beam_side_by_side.mp4",
        "Scenario 4: Overhead Low Beam 1.10m (Height-Aware Crouching)",
    )

    # Build title cards & concatenate complete Showcase MP4
    cards = out_dir / "_cards"
    cards.mkdir(exist_ok=True)
    make_title_card(
        cards / "c0_intro.mp4",
        "EMM + SuperMimic MVP",
        "Environment-aware Motion Matching on Unitree G1 (29-DoF)",
        [
            "Planner: 2D Body Ellipses + Vertical Clearance + IPC Log-Barrier (6.25 Hz CPU)",
            "Tracker: SuperMimic Differentiable World Model Policy (50 Hz, proprio + 10-frame history)",
            "Physics: Full MuJoCo Rigid-Body Collisions (200 Hz, DReCon Closed-Loop Sync)",
        ],
        duration_s=3.0,
    )
    make_title_card(
        cards / "c1_slalom.mp4",
        "1. Pillar Slalom Comparison",
        "Baseline Motion Matching vs. EMM + SuperMimic",
        ["Identical straight-forward command (1.10 m/s)", "Real rigid-body cylinder obstacles"],
        duration_s=2.0,
    )
    make_title_card(
        cards / "c2_corridor.mp4",
        "2. Narrow Corridor (1.10 m)",
        "EMM + SuperMimic Full-View Telemetry",
        ["Straight command through progressive 1.10 m glass corridor", "Real rigid-body corridor walls"],
        duration_s=2.0,
    )
    make_title_card(
        cards / "c3_dynamic.mp4",
        "3. Dynamic Moving Obstacles",
        "Baseline vs. EMM + SuperMimic (Zero User Input)",
        ["Stationary robot reacts autonomously to approaching rigid spheres"],
        duration_s=2.0,
    )
    make_title_card(
        cards / "c4_beam.mp4",
        "4. Overhead Low Beam (1.10 m)",
        "Baseline vs. EMM + SuperMimic (Vertical Clearance Feature)",
        ["Autonomous stand -> crouch -> recover sequence under 1.10 m solid beam"],
        duration_s=2.0,
    )

    seq = [
        cards / "c0_intro.mp4",
        cards / "c1_slalom.mp4",
        out_dir / "cmp_01_slalom_side_by_side.mp4",
        out_dir / "01b_slalom_emm.mp4",
        cards / "c2_corridor.mp4",
        out_dir / "cmp_02_corridor_side_by_side.mp4",
        out_dir / "02b_corridor_emm.mp4",
        cards / "c3_dynamic.mp4",
        out_dir / "cmp_03_dynamic_dodge_side_by_side.mp4",
        cards / "c4_beam.mp4",
        out_dir / "cmp_04_low_beam_side_by_side.mp4",
        out_dir / "04b_low_beam_emm.mp4",
    ]
    concat_txt = cards / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p}'" for p in seq) + "\n")
    showcase = out_dir / "emm_supermimic_mvp_showcase.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(showcase)],
        check=True,
    )
    print(f"[SHOWCASE READY] {showcase} ({showcase.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

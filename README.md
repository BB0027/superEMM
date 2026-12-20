# superEMM

[Videos](https://github.com/BB0027/superEMM/releases/tag/v0.1-mvp) | [EMM](https://arxiv.org/abs/2510.22632) | [SuperMimic](https://arxiv.org/abs/2610.28480)

Closed-loop obstacle avoidance for the Unitree G1 (29-DoF) in MuJoCo, combining Environment-aware Motion Matching (EMM), a proprioception-only SuperMimic tracker, and a simulated inverted Livox Mid-360 LiDAR pipeline.

| Pillar Slalom | Low Beam (1.10 m) |
| :---: | :---: |
| ![Pillar slalom](assets/demo_slalom_lidar.gif) | ![Low beam](assets/demo_low_beam_lidar.gif) |

Left: baseline motion matching without environment penalties. Right: LiDAR EMM + SuperMimic running from 10 Hz simulated Mid-360 point clouds with no ground-truth obstacle states.

## Overview

- Planner (`src/emm_planner.py`): two-stage representative-frame search using 2D projected body ellipses, vertical height intervals, and IPC log-barrier costs, with gait-commitment hysteresis, collision preemption, and inertialization smoothing.
- Tracker (`src/run_supermimic_train.sh`): `SuperMimic-GenCoord-G1` trained with `proprio` + 10-frame history (no global position), tracking a 10-frame (0.9 s) future reference window at 50 Hz.
- Perception (`src/lidar_perception.py`): simulated head-mounted Mid-360 (10 Hz, `360° x [-52°, +7°]`, 1.5 cm noise, 2% dropout, self-occlusion) with FK self-filtering, polar free-space clearing, local 2D ESDF / ceiling clearance map, and online dynamic obstacle velocity estimation. No tracker retraining is required when switching from oracle obstacles to LiDAR.

## Results

MuJoCo 200 Hz rigid-body contact evaluation (10,001-step tracker). Entries report `collision frames / min clearance (m) / travel x (m)`.

| Scenario | Baseline MM | Oracle EMM | LiDAR EMM | LiDAR EMM + Odom Noise (1 cm / 0.5°) |
| :--- | :---: | :---: | :---: | :---: |
| Pillar slalom | 125 / -0.072 / 5.77 | 0 / 0.359 / 8.48 | 0 / 0.439 / 9.33 | 0 / 0.426 / 9.52 |
| Narrow corridor (1.12 m) | 62 / -0.002 / 8.27 | 0 / 0.208 / 7.90 | 0 / 0.256 / 6.50 | 0 / 0.221 / 8.27 |
| Dynamic ball (zero cmd) | 38 / -0.024 / - | 0 / 0.736 / - | 0 / 0.919 / - | 0 / 0.818 / - |
| Low beam (1.10 m) | 280 / -0.079 / 1.39 | 0 / 0.179 / 6.41 | 0 / 0.172 / 8.28 | 0 / 0.173 / 8.18 |

In the low-beam scene under LiDAR + odometry noise, head height transitions from 1.13 m (pre) to 0.89 m mean / 0.88 m min (under beam) back to 1.12 m (post). Total CPU latency is 10-16 ms per update (mapping + ESDF: 4.3-5.7 ms; EMM search: 6.5-11.0 ms). Full logs are in [`results/metrics.json`](results/metrics.json) and [`results/lidar_metrics.json`](results/lidar_metrics.json).

| | |
| :---: | :---: |
| ![Corridor](assets/lidar_02_corridor.jpg) | ![Dynamic ball](assets/lidar_03_dynamic.jpg) |

## Setup

Clone [supermimic](https://github.com/HybridRobotics/supermimic) and [mjlab_research](https://github.com/HybridRobotics/mjlab_research) as siblings and install dependencies:

```bash
git clone https://github.com/HybridRobotics/supermimic.git
git clone https://github.com/HybridRobotics/mjlab_research.git
cd supermimic
uv sync
uv pip install imageio imageio-ffmpeg opencv-python-headless pillow
```

Scripts default to repo-relative paths and accept overrides via environment variables:

```bash
export SUPEREMM_ROOT="$(pwd)"
export GMR_ROOT="/path/to/GMR"
export LAFAN_DIR="/path/to/lafan1"
export GMR_G1_XML="${GMR_ROOT}/assets/unitree_g1/g1_mocap_29dof.xml"
export SUPERMIMIC_ROOT="/path/to/supermimic"
```

## Usage

Retarget 9 flat-ground LAFAN1 BVHs to Unitree G1 (mirrored to 18 clips, 214,594 frames @ 50 Hz) using a [GMR](https://github.com/YanjieZe/GMR) environment, then build the EMM database:

```bash
python src/retarget_lafan_g1.py
python src/build_emm_db.py
```

Train the SuperMimic tracker (~21 min for 10,001 iterations on a single GPU):

```bash
bash src/run_supermimic_train.sh g1_emm_proprio_10k 10001 1000 4096 100
```

Run a single scenario (`slalom | corridor | dynamic_dodge | low_beam`):

```bash
MUJOCO_GL=egl python src/sim_emm_supermimic.py \
  --actor /path/to/actor.pt \
  --scenario low_beam \
  --perception lidar \
  --out videos/low_beam_lidar.mp4
```

Render all 4 side-by-side comparisons and showcase reels:

```bash
MUJOCO_GL=egl python src/render_showcase.py --actor /path/to/actor.pt --out-dir videos/final_10k
MUJOCO_GL=egl python src/render_lidar_showcase.py \
  --actor /path/to/actor.pt \
  --out-dir videos/lidar_10k \
  --baseline-dir videos/final_10k
```

## Acknowledgements

Built on [EMM](https://arxiv.org/abs/2510.22632), [SuperMimic](https://arxiv.org/abs/2610.28480), [mjlab_research](https://github.com/HybridRobotics/mjlab_research), [GMR](https://github.com/YanjieZe/GMR), LAFAN1, and Unitree G1 models.

## License

Released under the [MIT License](LICENSE).

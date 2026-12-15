# superEMM

**Environment-aware Motion Matching (EMM) + SuperMimic** 闭环物理人形机器人（Unitree G1 29-DoF）避障与环境自适应 MVP。

- **EMM（Environment-aware Motion Matching，环境感知动作匹配）**：基于 Ponton 等人（SIGGRAPH Asia 2025, `arXiv:2510.22632`）的 2D 身体投影椭圆、垂直高度区间与 IPC 对数屏障（Log-Barrier）避障代价，在 CPU 上以两级代表帧稀疏搜索实时检索最优动作，并叠加面向双足物理硬件的**步态承诺滞回（Gait-Commitment Hysteresis）+ 碰撞紧急打断**与 **Inertialization（惯性化平滑）**。
- **SuperMimic**：基于 UC Berkeley / Hybrid Robotics（CoRL 2026, `arXiv:2610.28480`）的可微分世界模型全身动作跟踪框架，采用纯本体观测（`proprio` + 10 帧历史，无全局位置依赖），以 50 Hz 跟踪 EMM 输出的 0.9 s（10 帧）未来参考窗，在 MuJoCo 200 Hz 真实刚体碰撞仿真中闭环执行。
- **在线仿真激光雷达感知（Livox Mid-360 10 Hz，零真值泄漏）**：在 G1 头部倒装 Livox Mid-360（水平 360° × 垂直 `[-52°, +7°]`，1.5 cm 测距噪声 + 2% 丢点 + 自身肢体遮挡），通过 FK 自滤除、入射角加权背向填充、极坐标自由空间清除与在线聚类速度估计，实时维护局部 2D ESDF、头顶净高图与动态障碍物跟踪器（无需重训 SuperMimic）。

## 目录结构

```text
src/
├── retarget_lafan_g1.py      # GMR 批量重定向 9 个平地 LAFAN1 BVH 到 G1 29-DoF (50Hz) + 左右镜像增强
├── build_emm_db.py           # 离线构建 213k 帧 EMM 特征库 (27D Query + 4 步 2D 椭圆/高度 + 代表帧抽稀)
├── emm_planner.py            # EMM 两级检索器、IPC Log-Barrier、步态承诺与 Inertialization 窗口生成
├── lidar_perception.py       # 仿真倒装 Mid-360 激光雷达、FK 自滤除、局部 2.5D ESDF/头顶净高与动态目标跟踪
├── run_supermimic_train.sh   # SuperMimic-GenCoord-G1 (proprio + history 10) 训练启动脚本
├── sim_emm_supermimic.py     # EMM + SuperMimic 闭环 MuJoCo 刚体仿真与单景 1280x720 高清渲染（支持 GT / LiDAR）
├── render_showcase.py        # 4 场景 Oracle GT 批量对比仿真与 Showcase 剪辑
└── render_lidar_showcase.py  # 4 场景仿真 Mid-360 LiDAR 批量渲染、FAST-LIO2 噪声压测与 Showcase 剪辑
results/metrics.json          # Oracle GT 4 场景定量对比结果
results/lidar_metrics.json    # 仿真 Mid-360 LiDAR（含 FAST-LIO2 里程计噪声）定量结果
assets/                       # 关键帧预览图（Oracle GT 与 LiDAR 感知）
```

## 关键指令

### 1. 环境准备（`supermimic` + `mjlab_research`）

```bash
git clone https://github.com/HybridRobotics/supermimic.git
git clone https://github.com/HybridRobotics/mjlab_research.git
cd supermimic
uv sync
uv pip install imageio imageio-ffmpeg opencv-python-headless pillow
```

### 2. 重定向 LAFAN1 动捕库并构建 EMM 离线特征库

使用已安装 `general_motion_retargeting`（GMR）的环境运行（默认读取 9 个纯平地 LAFAN1 BVH，经左右镜像扩增为 18 clip / 214,594 帧 @ 50 Hz）：

```bash
# 2.1 并行重定向、贴地对齐、FK 镜像校验并打包为 mjlab MotionLoader 格式
/mnt2/ztx/gmr/.venv/bin/python src/retarget_lafan_g1.py

# 2.2 离线提取 27D Query 特征、4 步未来 2D 身体椭圆/高度区间及 16% 稀疏代表帧
/mnt2/ztx/gmr/.venv/bin/python src/build_emm_db.py
```

### 3. 训练 SuperMimic G1 全身跟踪器（单卡 ~21 分钟 / 10,001 步）

```bash
# 参数依次为: <run_name> <max_iterations> <save_interval> <num_envs> <log_interval>
bash src/run_supermimic_train.sh g1_emm_proprio_10k 10001 1000 4096 100
```

> 在 PokeCloud 多卡机上请通过 `exp submit --gpus 1 --vram-gb 18 ...` 排队提交；默认 `WANDB_MODE=disabled` 离线训练，权重保存至 `runs/logs/SuperMimic-GenCoord-G1/<timestamp>/actor.pt`。

### 4. 单场景闭环物理仿真与渲染

```bash
# EMM + SuperMimic（scenario 可选: slalom | corridor | dynamic_dodge | low_beam）
MUJOCO_GL=egl python src/sim_emm_supermimic.py \
  --actor /path/to/actor.pt \
  --scenario slalom \
  --out videos/slalom_emm.mp4

# 仿真 Livox Mid-360 激光雷达模式（零真值泄漏，可选 --odom-pos-std / --odom-yaw-std 注入里程计噪声）
MUJOCO_GL=egl python src/sim_emm_supermimic.py \
  --actor /path/to/actor.pt \
  --scenario low_beam \
  --perception lidar \
  --out videos/low_beam_lidar.mp4

# 标准 Motion Matching 基线对比（关闭环境特征惩罚）
MUJOCO_GL=egl python src/sim_emm_supermimic.py \
  --actor /path/to/actor.pt \
  --scenario slalom \
  --baseline \
  --out videos/slalom_baseline.mp4
```

### 5. 批量渲染全部 4 场景同屏对比与 Showcase 大片

```bash
# Oracle GT 对比视频与 Showcase
MUJOCO_GL=egl python src/render_showcase.py \
  --actor /path/to/actor.pt \
  --out-dir videos/final_10k

# 仿真 Mid-360 LiDAR 对比视频、FAST-LIO2 噪声压测与 Showcase
MUJOCO_GL=egl python src/render_lidar_showcase.py \
  --actor /path/to/actor.pt \
  --out-dir videos/lidar_10k \
  --baseline-dir videos/final_10k
```

## 评测结果（MuJoCo 200 Hz 真实刚体碰撞，10,001 步模型）

| 场景 | Baseline MM | Oracle GT EMM | **仿真 Mid-360 LiDAR EMM（零真值）** | **LiDAR EMM + FAST-LIO2 噪声（1 cm / 0.5°）** |
|---|---|---|---|---|
| 1. 柱林绕行（直行指令） | `125` 碰撞 / `-0.072 m` / `5.77 m` | `0` 碰撞 / `+0.359 m` / `8.48 m` | **`0`** 碰撞 / **`+0.439 m`** / **`9.33 m`** | **`0`** 碰撞 / **`+0.426 m`** / **`9.52 m`** |
| 2. 窄走廊 1.12 m | `62` 碰撞 / `-0.002 m` / `8.27 m` | `0` 碰撞 / `+0.208 m` / `7.90 m` | **`0`** 碰撞 / **`+0.256 m`** / **`6.50 m`** | **`0`** 碰撞 / **`+0.221 m`** / **`8.27 m`** |
| 3. 动态移动球（零输入） | `38` 碰撞 / `-0.024 m` | `0` 碰撞 / `+0.736 m` | **`0`** 碰撞 / **`+0.919 m`** | **`0`** 碰撞 / **`+0.818 m`** |
| 4. 低矮横梁 1.10 m | `280` 碰撞 / 顶死 `1.39 m` | `0` 碰撞 / `+0.179 m` / `6.41 m` | **`0`** 碰撞 / **`+0.172 m`** / **`8.28 m`**（`1.14→0.88→1.19 m`） | **`0`** 碰撞 / **`+0.173 m`** / **`8.18 m`**（`1.13→0.89→1.12 m`） |

> 感知 + 规划总计算耗时约 `10–16 ms/次`（纯 CPU：Mid-360 建图与 ESDF/动态跟踪 `4.3–5.7 ms` + EMM 两级检索 `6.5–11.0 ms`）。完整高清对比视频已附于本仓库 [Releases (`v0.1-mvp`)](https://github.com/BB0027/superEMM/releases/tag/v0.1-mvp)。

## 预览（仿真 Livox Mid-360 实时点云 + ESDF 感知雷达）

| 柱林绕行（LiDAR ESDF） | 窄走廊 1.12 m（LiDAR ESDF） |
|---|---|
| ![LiDAR Slalom](assets/lidar_01_slalom.jpg) | ![LiDAR Corridor](assets/lidar_02_corridor.jpg) |

| 动态移动球（LiDAR 聚类测速） | 低矮横梁 1.10 m（头顶净高图蹲行） |
|---|---|
| ![LiDAR Dynamic](assets/lidar_03_dynamic.jpg) | ![LiDAR Low Beam](assets/lidar_04_low_beam.jpg) |

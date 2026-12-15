# superEMM

**Environment-aware Motion Matching (EMM) + SuperMimic** 闭环物理人形机器人（Unitree G1 29-DoF）避障与环境自适应 MVP。

- **EMM（Environment-aware Motion Matching，环境感知动作匹配）**：基于 Ponton 等人（SIGGRAPH Asia 2025, `arXiv:2510.22632`）的 2D 身体投影椭圆、垂直高度区间与 IPC 对数屏障（Log-Barrier）避障代价，在 CPU 上以两级代表帧稀疏搜索实时检索最优动作，并叠加面向双足物理硬件的**步态承诺滞回（Gait-Commitment Hysteresis）+ 碰撞紧急打断**与 **Inertialization（惯性化平滑）**。
- **SuperMimic**：基于 UC Berkeley / Hybrid Robotics（CoRL 2026, `arXiv:2610.28480`）的可微分世界模型全身动作跟踪框架，采用纯本体观测（`proprio` + 10 帧历史，无全局位置依赖），以 50 Hz 跟踪 EMM 输出的 0.9 s（10 帧）未来参考窗，在 MuJoCo 200 Hz 真实刚体碰撞仿真中闭环执行。

## 目录结构

```text
src/
├── retarget_lafan_g1.py      # GMR 批量重定向 9 个平地 LAFAN1 BVH 到 G1 29-DoF (50Hz) + 左右镜像增强
├── build_emm_db.py           # 离线构建 213k 帧 EMM 特征库 (27D Query + 4 步 2D 椭圆/高度 + 代表帧抽稀)
├── emm_planner.py            # EMM 两级检索器、IPC Log-Barrier、步态承诺与 Inertialization 窗口生成
├── run_supermimic_train.sh   # SuperMimic-GenCoord-G1 (proprio + history 10) 训练启动脚本
├── sim_emm_supermimic.py     # EMM + SuperMimic 闭环 MuJoCo 刚体仿真与单景 1280x720 高清渲染
└── render_showcase.py        # 4 场景批量对比仿真、Side-by-Side 合成与 Showcase 视频剪辑
results/metrics.json          # 4 场景真实刚体碰撞定量对比结果
assets/                       # 4 场景 Baseline vs EMM 关键帧对比预览图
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

# 标准 Motion Matching 基线对比（关闭环境特征惩罚）
MUJOCO_GL=egl python src/sim_emm_supermimic.py \
  --actor /path/to/actor.pt \
  --scenario slalom \
  --baseline \
  --out videos/slalom_baseline.mp4
```

### 5. 批量渲染全部 4 场景同屏对比与 Showcase 大片

```bash
MUJOCO_GL=egl python src/render_showcase.py \
  --actor /path/to/actor.pt \
  --out-dir videos/final_10k
```

## 评测结果（MuJoCo 200 Hz 真实刚体碰撞，10,001 步模型）

| 场景 | Baseline MM + SuperMimic | **EMM + SuperMimic** |
|---|---|---|
| 1. 柱林绕行（直行指令） | 碰撞 `125` 帧，最小净空 `-0.072 m`，行进 `5.77 m` | 碰撞 **`0`** 帧，零摔倒，净空 **`+0.359 m`**，行进 **`8.48 m`** |
| 2. 窄走廊 1.12 m（偏心直行） | 碰撞 `62` 帧，最小净空 `-0.002 m`，行进 `8.27 m` | 碰撞 **`0`** 帧，零摔倒，净空 **`+0.208 m`**，行进 **`7.90 m`** |
| 3. 动态移动球（零用户输入） | 碰撞 `38` 帧，被推退至 `(-1.61, -0.84)` | 碰撞 **`0`** 帧，零摔倒，净空 **`+0.736 m`**，撤避至 `(-1.00, +1.54)` |
| 4. 低矮横梁 1.10 m（垂直避障） | 碰撞 `280` 帧，顶死在 `1.39 m` 处无法通过 | 碰撞 **`0`** 帧，零摔倒，净空 **`+0.179 m`**，直立 `1.15 m` → 蹲行 `0.90 m` → 恢复 `1.13 m`，行进 **`6.41 m`** |

> 完整高清对比视频（含 75 s Showcase 大片与 4 组同屏对比 MP4）已附于本仓库 [Releases (`v0.1-mvp`)](https://github.com/BB0027/superEMM/releases/tag/v0.1-mvp)。

## 预览

| 柱林蛇形绕行 | 窄走廊穿行 |
|---|---|
| ![Slalom](assets/01_slalom.jpg) | ![Corridor](assets/02_corridor.jpg) |

| 动态移动球闪避 | 低矮横梁蹲行钻过 |
|---|---|
| ![Dynamic Dodge](assets/03_dynamic.jpg) | ![Low Beam](assets/04_low_beam.jpg) |

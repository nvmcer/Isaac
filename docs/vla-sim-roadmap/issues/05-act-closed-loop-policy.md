# 05 — 训练并部署首个 ACT 抓放策略

**What to build:** 使用示范数据训练一个 ACT 视觉模仿策略，并将其接回 Isaac Sim 闭环运行。用户能够选择红方块到蓝盒子的任务，让策略仅依赖摄像头和机器人状态完成抓放，而不是读取仿真器中的物体真实坐标。

**Blocked by:** 04 — 生成随机化多任务示范数据集.

**Status:** complete

- [x] 训练流程可在 RTX 4070 Ti 12GB 上运行，并记录可复现的配置、随机种子和模型检查点。
- [x] 策略输入仅包含固定 RGB 摄像头与可部署的机器人本体状态，不包含物体真实位姿、分割真值或脚本阶段编号。
- [x] 策略输出与数据集动作定义一致，并通过动作限幅、工作空间约束和夹爪状态约束后进入控制器。
- [x] 提供从训练检查点启动 Isaac Sim 闭环推理的完整入口，不要求人工逐步触发动作。
- [x] 对至少 50 个未见位置 episode 执行批量评测，并分别记录抓取成功率、放置成功率和整任务成功率。
- [x] 在固定基准集上达到至少 80% 的整任务成功率；评测失败时保留代表性视频或轨迹用于诊断。
- [x] 记录推理延迟、峰值显存和仿真运行速度，确认本地硬件能够稳定完成闭环执行。

**Evidence:** `outputs/act_offset/launch-config.json` and
`outputs/act_offset/checkpoints/last/pretrained_model` record the reproducible
10,000-optimizer-step CUDA run (seed 42, effective batch 32); training reports
record about 2.0 GB peak VRAM. `data/lerobot_act_offset_train/integrity-check.json`
records 80 episodes and 7,931 frames using episode-relative EEF targets.
`artifacts/calibration/red-blue-rgb-v3-linear-release.json` records the
demonstration-fitted RGB-only residual calibration and its errors; it consumes
camera pixels rather than simulator poses or segmentation truth.
`artifacts/act-offset-formal-eval-v3/report.md` records 50 unseen-position
episodes: 98% grasp, 86% place/task success, 9.64 ms mean inference latency,
220 MB policy-worker peak VRAM, and 7.46 s mean simulated episode duration.
The adjacent `videos/index.json` points to reproducible representative success
and failure MP4s and their recorded trajectories.

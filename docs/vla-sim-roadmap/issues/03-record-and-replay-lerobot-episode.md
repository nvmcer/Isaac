# 03 — 记录并回放一条 LeRobot 兼容轨迹

**What to build:** 让用户运行一次成功抓放后得到一条可训练、可检查、可回放的示范轨迹。轨迹采用锁定版本的 LeRobotDataset 兼容格式，并将仿真运行环境与模型训练环境隔离，避免 Isaac Sim 与机器学习依赖互相破坏。

**Blocked by:** 01 — 搭建红方块到蓝盒子的可验证抓放场景.

**Status:** complete

- [x] 明确并锁定 Isaac Sim 运行环境、LeRobot 训练环境及其关键依赖版本，二者可以独立创建和验证。
- [x] 每个时间步记录固定摄像头 RGB、机器人关节状态、夹爪状态、执行动作和时间信息。
- [x] 每个 episode 记录自然语言指令、任务标识、随机种子、成功结果及必要的场景元数据。
- [x] 动作定义清晰且一致，优先使用末端执行器相对位姿加夹爪命令，并记录其归一化约定和控制频率。
- [x] 一条成功 episode 可被 LeRobot 数据加载器读取，字段形状、时间长度和视频帧数量通过完整性检查。
- [x] 记录的动作可在相同初始种子下回放，并再次达到场景成功条件。
- [x] 提供最小数据检查结果，能快速发现丢帧、NaN、状态与动作错位或 episode 截断。

**Evidence:** `artifacts/record-v2.json` and `artifacts/replay-v2-result.json`
record successful capture and same-seed physical replay;
`artifacts/lerobot-smoke-2/integrity-check.json` records an official LeRobot
0.4.3 export/reload check covering 82 frames.

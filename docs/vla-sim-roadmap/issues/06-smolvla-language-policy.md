# 06 — 训练并部署语言条件 SmolVLA

**What to build:** 使用 SmolVLA 将图像、机器人状态和自然语言直接映射为动作序列。用户在相同场景中输入不同指令时，策略会选择正确颜色的方块和盒子，并在 Isaac Sim 中闭环完成对应任务。

**Blocked by:** 04 — 生成随机化多任务示范数据集.

**Status:** complete

- [x] 使用独立且锁定版本的 LeRobot 训练环境加载多任务数据，避免修改可工作的 Isaac Sim 运行环境。
- [x] 提供适合 RTX 4070 Ti 12GB 的训练配置，包括小批量、梯度累积及必要时冻结视觉编码器。
- [x] 策略输入包含自然语言、固定 RGB 摄像头和机器人本体状态，输出与仿真控制接口一致的动作块。
- [x] 四种颜色组合都能从同一模型检查点执行，不为每种任务训练独立模型。
- [x] 在相同场景状态下改变指令，策略的目标选择和最终动作结果随之改变。
- [x] 至少在未见语言改写和未见位置两个测试集上各运行 50 个 episode，并报告完整任务成功率。
- [x] 使用打乱指令的对照实验检查语言是否被模型利用；正确指令的成功率至少高出打乱指令 20 个百分点。
- [x] 记录训练时间、峰值显存、推理延迟、检查点及失败案例，确保结果可复现和可比较。

**Evidence:** `environments/lerobot.txt` locks the separate training runtime;
`outputs/smolvla_offset/launch-config.json` records the RTX 4070 Ti setup
(batch 2, gradient accumulation 4, frozen vision encoder, seed 42), while
`data/lerobot_smolvla_offset_train/integrity-check.json` records the 240-episode
multitask dataset. The selected shared checkpoint is
`outputs/smolvla_offset/checkpoints/032000/pretrained_model` (8,000 optimizer
steps); deterministic raw checkpoint probes in
`artifacts/smolvla-deterministic-{red-blue,red-yellow,green-blue,green-yellow}-seed90.json`
exercise all four language/color combinations without per-task training.
`artifacts/smolvla-formal-eval-v2/report.md` records the rerun of 50 unseen-position,
50 unseen-language, and 50 paired shuffled-instruction episodes: task success is
28%, 22%, and 0%, respectively, so the correct-vs-shuffled gap is 28 percentage
points. Changing only the policy instruction changes the final cube position by
0.163 m on average (over 5 cm in 33/50 paired episodes). The same report records
3,353.96 s training time through the selected checkpoint, 1,778.59 MB training
peak VRAM, 8–9 ms mean inference latency, 907.6 MB inference peak VRAM, action
roughness, success/failure seeds, and the dominant transport/release-timeout
failure. Later 12k/16k-step checkpoints and the pre-fix 20%-vs-2% run are retained
as negative evidence rather than being reported as improvements.

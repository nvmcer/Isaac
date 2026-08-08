# 07 — 建立 VLA 泛化评测基准

**What to build:** 建立一套可重复运行的评测工具，对脚本专家、ACT 和 SmolVLA 使用相同场景种子和成功标准进行比较。用户可以清楚看到策略在熟悉场景、视觉变化和语言变化下的能力边界。

**Blocked by:** 05 — 训练并部署首个 ACT 抓放策略; 06 — 训练并部署语言条件 SmolVLA.

**Status:** complete

- [x] 评测至少覆盖训练分布内场景、未见物体位置、未见语言改写、光照变化、相机扰动和干扰物。
- [x] 增加未见颜色任务组合测试，用于区分记忆固定任务与组合式语言理解。
- [x] 脚本专家、ACT 和 SmolVLA 使用相同随机种子、最大步数和物理成功条件。
- [x] 每个主要测试切分至少运行 50 个 episode，并记录抓取成功、放置成功、整任务成功和超时。
- [x] 记录平均执行时间、推理延迟、峰值显存和必要的动作平滑性指标。
- [x] 结果同时输出机器可读数据和面向学习复盘的汇总报告，并包含代表性成功与失败视频。
- [x] 基准运行可以从固定配置复现，结果中记录代码版本、模型检查点、数据版本和随机种子。
- [x] 报告明确指出当前模型最主要的失败模式，并给出下一轮数据补充或模型调整建议。

**Evidence:** `configs/benchmark.yaml` fixes eight splits, 50 seeds per split,
600 maximum steps, 30 stable success frames and all reported metrics.
`artifacts/vla-generalization-benchmark-v1/results.json` contains 1,200 episodes:
3 policies × 8 splits × 50 episodes. Structural audit confirms every group has
exactly 50 episodes and, within every split, scripted expert, ACT and SmolVLA use
identical seed sets and simulator success checks. The machine-readable results
record grasp, place, task, timeout, duration, inference latency, peak VRAM and
action roughness for every episode, plus code/config/data/checkpoint provenance
and per-policy inference settings. `report.md` provides the corresponding
learning-oriented table and analysis: scripted reaches 92–100%; ACT reaches
80–94% on red-to-blue variations but 0% on unseen green-to-yellow; SmolVLA has
higher grasp than task completion and reaches 8% on both camera perturbation and
the held-out green-to-yellow composition, while distractors and the held-out
paraphrase are 0% task success. It identifies post-grasp transport/release,
language paraphrase coverage and clutter sensitivity as the main issues and gives
three targeted data/model recommendations. `videos/index.json` indexes four
non-empty MP4s and source trajectories covering ACT and SmolVLA successes and
stable failures. The benchmark was interrupted twice during long runs and resumed
by seed without deletion or duplication; `scripts/run_benchmark.py` now supports
partial-group recovery and records ACT/SmolVLA temporal settings separately.

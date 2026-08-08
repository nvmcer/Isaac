# 01 — 搭建红方块到蓝盒子的可验证抓放场景

**What to build:** 将现有 Isaac Sim-only Franka 示例升级为一个可重复运行的最小抓放任务。用户启动后能看到 NVIDIA 官方 Franka Panda 抓起红色方块、放入开放式蓝色盒子，并能在有界面和无界面模式下得到明确的成功或失败结果。

**Blocked by:** None — can start immediately.

**Status:** complete

- [x] 场景使用 NVIDIA 官方 Franka Panda 资产，并包含红色动态方块、开放式蓝色盒子、地面、灯光和固定 RGB 摄像头。
- [x] 场景直接基于 Isaac Sim 运行，不依赖 Isaac Lab。
- [x] 支持通过随机种子改变方块和盒子的可达位置，同时避免初始碰撞和明显不可解布局。
- [x] 脚本控制器完整执行接近、下降、夹持、抬起、搬运、释放和撤离流程。
- [x] 成功判定要求方块进入盒子内部并稳定保持若干仿真帧，不能仅以动作序列执行完毕作为成功。
- [x] 支持运行单个可视化 episode，以及在无界面模式下批量运行并汇总成功率。
- [x] 使用固定的一组 100 个随机种子验证，脚本控制器成功率达到 95% 或以上。
- [x] 使用说明覆盖启动方式、随机种子、批量验证和成功判定。

**Evidence:** `artifacts/benchmark-100.json` records 100/100 physical successes
for fixed seeds 0–99; `artifacts/benchmark-100-report/report.md` contains the
machine-derived scorecard.

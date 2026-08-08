# 04 — 生成随机化多任务示范数据集

**What to build:** 将脚本专家变成可批量运行的数据发生器，为四种颜色组合自动生成高质量成功示范。生成的数据覆盖位置、视觉和语言变化，并带有无泄漏的训练、验证和测试划分，可直接供模仿学习使用。

**Blocked by:** 02 — 用自然语言选择抓取对象和目标容器; 03 — 记录并回放一条 LeRobot 兼容轨迹.

**Status:** complete

- [x] 为红/绿方块和蓝/黄盒子的四种任务组合分别生成示范，每种组合至少包含 100 条成功 episode。
- [x] 随机化覆盖方块和盒子位置、灯光强度、相机小幅扰动，并能按配置加入无关干扰物。
- [x] 每种任务包含多种语言改写，且保留一组从未进入训练集的改写用于测试。
- [x] 只有通过物理成功条件的轨迹进入成功示范集；失败轨迹保留单独日志及失败原因统计。
- [x] 训练、验证和测试按随机种子及场景变化划分，测试集位置不能只是训练轨迹的重复采样。
- [x] 至少保留一个未见位置测试集和一个未见语言改写测试集，并记录其构造规则。
- [x] 数据生成可中断后续跑，不会覆盖已有有效 episode 或产生重复标识。
- [x] 生成数据质量报告，汇总任务分布、episode 长度、成功率、动作范围和异常数量。

**Evidence:** `data/vla_multitask/validation-report.json` passes with zero
errors and zero anomalies. It records 100 successful base episodes plus 10
isolated unseen-language episodes for each of the four tasks. Nine failed
physical attempts are retained with reason statistics in
`data/vla_multitask/failures/` and `quality-report.json`.

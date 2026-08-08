# 02 — 用自然语言选择抓取对象和目标容器

**What to build:** 在抓放场景上增加一个语言任务入口。用户输入“抓起红色方块，放入蓝色盒子里”等指令后，系统结合当前场景对象生成经过校验的结构化任务，并调用已有抓放技能完成指定操作。

**Blocked by:** 01 — 搭建红方块到蓝盒子的可验证抓放场景.

**Status:** complete

- [x] 场景至少提供红色与绿色方块、蓝色与黄色盒子，可组成四种不同的抓放目标组合。
- [x] 语言模块输出明确的抓取对象和放置目标，执行模块不直接接受未经校验的自由文本。
- [x] 每种任务支持多种中文表达，并至少包含一种英文表达。
- [x] 在完全相同的场景中，更换指令会选择不同的方块或盒子，而不是执行固定动作。
- [x] 对不存在、歧义或不支持的对象给出明确错误，并且机械臂保持安全状态、不盲目执行。
- [x] 可通过一条启动命令传入自然语言指令，并在界面或日志中看到解析结果、执行阶段和最终结果。
- [x] 为全部受支持指令、同义改写和错误输入提供自动化验证。

**Evidence:** `tests/test_language.py` covers every declared paraphrase and
invalid input; `artifacts/green-yellow.json` records a physically successful
non-default language-selected task.

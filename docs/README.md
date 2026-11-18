# 文档索引

本目录集中保存长期有效的共识。新成员按下表顺序阅读；日常运行输出不进入这里。

| 文档 | 唯一负责的内容 |
| --- | --- |
| [PROJECT.md](PROJECT.md) | 范围、验收目标、分工及待确认事项；不编排训练参数 |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 目录职责、依赖方向和模块交接接口 |
| [DATA.md](DATA.md) | 数据来源、标签、清单格式与防泄漏要求 |
| [TRAINING.md](TRAINING.md) | 唯一训练指南：按实际效果动态调参、配置使用、日志、权重与断点恢复 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 分支、合并、评审与提交前检查 |
| [DELIVERY.md](DELIVERY.md) | 分阶段检查和最终演示、报告验收 |

训练规划与调参方法只在 TRAINING.md 维护；配置的实际数值以 `configs/` 和运行快照为准，不把默认值写成必须执行的路线。各级 README 只说明目录职责和入口，不复制超参表。`experiments/` 仅保存精选结果索引，不另设固定训练计划表；实际结果与验收状态放 DELIVERY.md，原始证据保留在 `outputs/`。

AI 行为约定见根目录 [AGENT.md](../AGENT.md)。新增文档前先判断能否更新上表中的权威文档；不为每次训练、调参、代码修改创建报告或另一份指南。课程原始附件保留原位，当前执行规则以本索引所列文档为准。

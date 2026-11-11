# 实验索引

| 文件 | 用途 |
| --- | --- |
| `plan.csv` | E01–E12 的计划、负责人和状态；实际参数只在 configs 中维护 |
| `results.csv` | 人工确认的有效运行和产物获取位置，当前只有表头 |

计划状态建议使用 planned/running/reviewed，是否有效须检查实际产物。一次实验可有多次 run，失败和重复尝试不得重复计入调参数量。正式运行日志放 `outputs/runs/`；本地自动汇总放 `outputs/run_index.csv`。

`artifact_uri` 填团队可访问的产物包位置，`artifact_sha256` 为该包哈希；不能以个人绝对路径冒充可共享成果。实验标准见 [训练规范](../docs/TRAINING.md)。

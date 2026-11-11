# 脚本索引

当前统一入口为 `manage.py`，从仓库根目录执行：

| 命令 | 行为 |
| --- | --- |
| `python scripts/manage.py validate` | 校验全部配置及实验矩阵，不需要数据或 Paddle |
| `python scripts/manage.py show --experiment E02` | 展示合并后的配置 |
| `python scripts/manage.py prepare --experiment E02 --owner name` | 校验固定数据清单和干净源码版本，生成 prepared 运行 |
| `python scripts/manage.py summarize` | 从 outputs/runs 汇总至 outputs/run_index.csv |

训练、评估、预测入口在实现后补充。管理工具不会自动训练、安装依赖或修改实验结果。详细运行管理要求见 [训练规范](../docs/TRAINING.md)。

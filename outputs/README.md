# 训练产物索引

两个模型按目录隔离，每次运行再使用独立 run_id。目录由入口自动创建；只提交经核验的白名单训练证据。

| 路径 | 用途 |
| --- | --- |
| `runs/resnet18/<run_id>/` | ResNet18 全量训练的配置、输入快照、状态、日志、权重、评估 |
| `runs/vgg11/<run_id>/` | VGG11 全量训练，同样的内部布局 |
| `测试训练/<model>/<run_id>/` | 历史小样本测试训练，保留原运行编号、指标、权重和快照 |
| `run_index.csv` | 管理工具仅汇总 `runs/` 中的全量训练 |
| `report_figures_20261127/` | 经核验的 8 组训练图表、绘图 CSV、生成脚本与来源记录，见[交付索引](../reports/README.md) |
| `plot_data/resnet18_best_training_history.csv` | 最佳 ResNet18 恢复训练后的完整 15 轮序列，避免重复拼接父子日志 |

单次运行的 `checkpoints/` 存 best/last 别名、latest.json 指向的最近两份完整断点及逐轮 epoch_XXX.pdparams；恢复新建子运行，父目录和权重保留。`metrics_steps.csv`、`metrics_epochs.csv`、`console.log` 存日志；`evaluation/val/` 或 `evaluation/test/` 存评估。不要把权重移动到另一个模型或运行目录后继续训练。

白名单归档配置与来源快照、运行状态与摘要、终端与事件日志、批次和逐轮指标、逐类指标、模型摘要、训练曲线及已有验证评估。权重、优化器与续训断点、锁文件、环境快照和重复的输入清单留在本地，团队接收权重用独立产物包。Git 中的日志归档不能直接用于续训。不得覆盖、手工改分数或无确认删除运行；共享成果先验收并更新 `experiments/results.csv`。规划、动态调参及完整运行约定统一见 [训练指南](../docs/TRAINING.md)。历史测试训练可重载验证评估，不进入正式汇总。

每轮自动生成 training_curves.png、metrics_history.csv 和 validation_per_class_history.json。metrics_epochs.csv 仅本进程新完成轮次，metrics_history.csv 是恢复历史加当前已提交轮次；比较曲线使用后者，避免重复拼接。

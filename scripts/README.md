# 脚本索引

| 入口 | 用途 |
| --- | --- |
| `resnet/train.py` | ResNet18 全量训练、启动前检查、断点恢复 |
| `vgg/train.py` | VGG11 全量训练、启动前检查、断点恢复 |
| `manage.py` | `show --model <模型>` 查看有效配置；`summarize` 汇总正式运行 |

两个模型复用同一个训练器和数据清单。启动命令及参数调整见[训练指南](../docs/TRAINING.md)，权重与日志位置见[产物索引](../outputs/README.md)。

评估入口为 `python -m traffic_sign.evaluation.evaluate --run <完整运行目录> --split val`，需先设置 `PYTHONPATH=src`。官方测试集留到最终模型冻结后使用。

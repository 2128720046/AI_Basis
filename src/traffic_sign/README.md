# 核心代码索引

| 模块 | 职责与状态 |
| --- | --- |
| `config.py` | 共享训练配置与参数覆盖校验 |
| `run_management.py` | 正式运行准备、输入/环境/源码快照及索引汇总 |
| `data/` | 清单检查、数据准备、Paddle Dataset 与共享 PIL 预处理 |
| `models/` | Paddle 模型工厂；resnet.py 与 vgg.py 分别维护结构 |
| `training/` | Paddle 公共训练循环、全量训练、断点恢复、曲线、状态与日志 |
| `evaluation/` | Paddle 权重重载、验证/测试指标和逐类导出 |
| `inference/` | 运行快照校验、共享单图预测与命令行入口 |

使用 [脚本入口](../../scripts/README.md) 分别训练两个模型；权重和日志按 [产物目录](../../outputs/README.md) 隔离。运行时使用 PaddlePaddle；旧框架权重不兼容，需重新训练。CPU 批次断点恢复、配置覆盖及自动训练曲线已接入，使用范围和操作见训练规范。

模块合同见 [架构接口](../../docs/ARCHITECTURE.md)，训练条件见 [训练规范](../../docs/TRAINING.md)。

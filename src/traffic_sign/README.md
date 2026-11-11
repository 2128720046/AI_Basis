# 核心代码索引

| 模块 | 职责与状态 |
| --- | --- |
| `config.py` | 已实现配置合并、类型/约束和实验差异校验 |
| `run_management.py` | 已实现运行准备、输入/环境/源码快照及索引汇总 |
| `data/` | 已实现清单检查；数据下载、划分器和图像处理待实现 |
| `models/` | VGG11、ResNet18 和统一模型工厂待实现 |
| `training/` | 公共训练循环、日志、checkpoint 和恢复待实现 |
| `evaluation/` | 验证/最终测试、图表和错例分析待实现 |
| `inference/` | 本地单图预测待实现 |

模块合同见 [架构接口](../../docs/ARCHITECTURE.md)，产物要求见 [训练规范](../../docs/TRAINING.md)。小模块不另建 README；新增重要模块时更新本索引。

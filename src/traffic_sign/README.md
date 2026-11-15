# 核心代码索引

| 模块 | 职责与状态 |
| --- | --- |
| `config.py` | 已实现配置合并、类型/约束和实验差异校验 |
| `run_management.py` | 已实现运行准备、输入/环境/源码快照及索引汇总 |
| `data/` | 已实现清单检查、数据准备（`prepare`）、Dataset 与统一预处理 |
| `models/` | 已实现 VGG11、ResNet18 与统一模型工厂 `build_model(config)` |
| `training/` | 已实现配置驱动的公共训练循环、逐轮指标、best/last 权重与摘要 |
| `evaluation/` | 已实现验证/测试评估、指标、逐类统计、混淆矩阵与错例导出 |
| `inference/` | 本地单图预测待实现 |

训练入口 `python -m traffic_sign.training.train --experiment E01`，评估入口 `python -m traffic_sign.evaluation.evaluate --run <运行目录> --split test`。实现使用 PyTorch；运行目录的管理工具尚未与 `training` 自动串联。

模块合同见 [架构接口](../../docs/ARCHITECTURE.md)，产物要求见 [训练规范](../../docs/TRAINING.md)。小模块不另建 README；新增重要模块时更新本索引。

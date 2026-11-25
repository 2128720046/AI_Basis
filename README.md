# 交通标志图像分类课设

基于 GTSRB 的 43 类交通标志图像分类项目，使用 PaddlePaddle 对比 VGG11 与 ResNet18，完成训练、验证分析、最终评估和本地图片预测。两个模型的启动入口与产物目录独立，共用数据处理和训练器；本地 Web 预测已实现，完整报告仍待完成。

## 从这里开始

1. 阅读 [项目共识](docs/PROJECT.md)，了解范围、结果目标和分工。
2. 开发前阅读 [协作规范](docs/CONTRIBUTING.md) 与 [架构接口](docs/ARCHITECTURE.md)。
3. 训练统一阅读 [动态调参与运行指南](docs/TRAINING.md)：ResNet18 和 VGG11 从头训练时共用完整的固定训练集；后续根据验证曲线调整超参。
4. 数据约束见 [数据规范](docs/DATA.md)，已完成和未完成事项见 [交付验收](docs/DELIVERY.md)。
5. AI 开发遵守 [AGENT.md](AGENT.md)；完整文档职责见 [文档索引](docs/README.md)。

## 环境与运行入口

在仓库根目录创建环境并安装依赖；已有可用环境无需重复创建：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

训练、配置检查、恢复和曲线查看统一见 [训练指南](docs/TRAINING.md#当前训练入口与产物位置)。实际参数由本次配置和运行快照确定；固定的是数据隔离和可追溯要求，不是整套超参。6000 张的历史结果归档为“测试训练”。

本地单图预测 Web 面板：`python apps/web/app.py` 默认登记 resnet18、vgg11 各自最新的 best.pdparams；也可用 `--run outputs/runs/<model>/<run_id>` 显式登记，重复传入可登记多个运行。接口与页面约定见 [应用索引](apps/README.md)。

源码入口见 [脚本索引](scripts/README.md)，产物位置见 [产物索引](outputs/README.md)。原始图片放 `data/`，标签及固定划分放 `metadata/`。管理工具只准备或汇总运行，不代表真实训练已完成。

## 目录索引

| 目录或文件 | 职责 | 索引 |
| --- | --- | --- |
| `docs/` | 共识、接口、唯一训练指南与交付验收 | [文档索引](docs/README.md) |
| `configs/` | 默认值与本次按需调整的训练配置 | [配置索引](configs/README.md) |
| `metadata/` | 标签、固定划分、样本统计 | [数据元信息索引](metadata/README.md) |
| `src/traffic_sign/` | 数据、模型、训练、评估、推理核心模块 | [代码索引](src/traffic_sign/README.md) |
| `scripts/` | 两模型启动和运行管理入口 | [脚本索引](scripts/README.md) |
| `apps/` | 展示应用，调用核心推理模块 | [应用索引](apps/README.md) |
| `tests/` | 配置、数据隔离和训练流程检查 | [测试索引](tests/README.md) |
| `experiments/` | 人工确认的精选结果索引，不预排训练任务 | [结果索引](experiments/README.md) |
| `data/` | 本地原始与派生数据 | [数据索引](data/README.md) |
| `outputs/` | 独立运行的配置、日志、曲线和权重 | [产物索引](outputs/README.md) |
| `reports/` | 最终报告、精选图表和答辩材料 | [交付索引](reports/README.md) |
| `AGENT.md` | AI 开发规范的唯一正文 | [AI 规范](AGENT.md) |

原有课程材料保留原位，作为背景资料；当前训练决策以 TRAINING.md 和实际运行证据为准。只更新现有权威文档，不为每次尝试新增规划、报告或说明文件。

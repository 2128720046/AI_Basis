# 交通标志图像分类课设

基于 GTSRB 的 43 类交通标志图像分类项目，使用 PaddlePaddle，对比 VGG11 与 ResNet18，完成训练、调参、评估和本地图片预测。

当前状态：已建立项目骨架、训练规范和实验管理工具；尚未实现数据下载、模型训练、评估或 Web 推理。不要把骨架检查通过写成模型训练完成。

## 从这里开始

1. 阅读 [项目共识](docs/PROJECT.md)，了解范围、分工和验收目标。
2. 开发前阅读 [协作规范](docs/CONTRIBUTING.md) 与 [架构和接口](docs/ARCHITECTURE.md)。
3. 训练前阅读 [训练规范](docs/TRAINING.md) 与 [数据规范](docs/DATA.md)。
4. AI 开发遵守 [AGENT.md](AGENT.md)；全部规范见 [文档索引](docs/README.md)。

## 当前可以运行的命令

在项目根目录使用 Python 3.10 或更高版本。以下管理工具只使用标准库，不要求安装 PaddlePaddle。

```powershell
python scripts/manage.py validate
python scripts/manage.py show --experiment E02
python scripts/manage.py prepare --experiment E02 --owner your-name
python scripts/manage.py summarize
python -m unittest discover -s tests -v
```

`validate` 检查全部实验配置及差异；`show` 展示合并后的完整配置；`prepare` 在数据清单可用且检查通过后，创建独立的运行目录并保存输入快照；`summarize` 将运行状态汇总到 `outputs/run_index.csv`。目前未准备数据时，`prepare` 会明确报错，不会伪造运行结果。

正式训练入口尚未实现。训练依赖版本须在实际训练设备上完成试跑后统一锁定，见 [环境要求](docs/TRAINING.md#环境与首次试跑)。

## 目录索引

| 目录或文件 | 职责 | 索引 |
| --- | --- | --- |
| `docs/` | 项目共识、接口、训练与协作规范 | [规范索引](docs/README.md) |
| `configs/` | 共享默认值与 E01–E12 实验差异 | [配置索引](configs/README.md) |
| `metadata/` | 标签、数据划分、样本统计 | [数据元信息索引](metadata/README.md) |
| `src/traffic_sign/` | 数据、模型、训练、评估、推理核心模块 | [代码索引](src/traffic_sign/README.md) |
| `scripts/` | 从根目录启动的管理入口 | [脚本索引](scripts/README.md) |
| `apps/` | 展示应用，调用核心推理模块 | [应用索引](apps/README.md) |
| `tests/` | 配置、数据约束及管理工具检查 | [测试索引](tests/README.md) |
| `experiments/` | 人工维护的实验计划与精选结果索引 | [实验索引](experiments/README.md) |
| `data/` | 原始与派生数据，本地存放 | [本地数据索引](data/README.md) |
| `outputs/` | 每次运行的日志、权重和导出结果，本地存放 | [产物索引](outputs/README.md) |
| `reports/` | 最终报告、选定图表与答辩材料 | [交付索引](reports/README.md) |
| `AGENT.md` | AI 开发规范的唯一正文 | [AI 规范](AGENT.md) |

当前根目录原有的课程材料、报告脚本及临时目录保留原位。它们不属于训练程序；没有迁移或删除，后续整理时需单独确认。新代码和新产物按以上目录归档。

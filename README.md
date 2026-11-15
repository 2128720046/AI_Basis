# 交通标志图像分类课设

基于 GTSRB 的 43 类交通标志图像分类项目，对比 VGG11 与 ResNet18，完成训练、调参、评估和本地图片预测。

当前状态：已实现数据准备（43 类标签、track 分组划分、三份固定清单）、两个模型与公共训练/评估流程，并完成小轮数预实验；12 组正式实验、Web 推理和完整报告尚未完成。实现基于 PyTorch，团队若统一 PaddlePaddle 需迁移。预实验只用于验证流程，不作为正式结果。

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

数据、训练与评估入口（需先按 `requirements.txt` 安装依赖，并把 GTSRB 解压到 `data/gtsrb/`）：

```powershell
$env:PYTHONPATH = "src"
python -m traffic_sign.data.prepare --experiment E01   # 生成 metadata 下的标签、清单与统计
python -m traffic_sign.training.train --experiment E01 # 按配置训练，产物在 outputs/runs/
python -m traffic_sign.evaluation.evaluate --run outputs/runs/<run_id> --split test
```

训练脚本严格读取 `configs/` 合并后的配置，镜像地址、设备等变化写入配置或实验差异文件，不在代码里静默覆盖。默认 `runtime.device` 为 `gpu:0`；CPU 机器需在配置中改为 `cpu` 或显式传 `--device cpu`。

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

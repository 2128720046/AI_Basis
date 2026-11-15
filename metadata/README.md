# 数据元信息索引

本目录提交小型、固定、可复核的数据定义。GTSRB 已解压到 `data/gtsrb/`（不提交 Git），以下文件由 `python -m traffic_sign.data.prepare` 生成并提交。

| 路径 | 内容 |
| --- | --- |
| `label_map.json` | 经官方标签核对的 43 类映射 |
| `splits/train.csv`、`val.csv`、`test.csv` | 固定清单：sample_id、相对路径、标签、track、SHA256 |
| `dataset_summary.json` | 来源、目录快照哈希、划分算法与种子、各子集与逐类统计、排除记录 |

格式与验收详见 [数据规范](../docs/DATA.md)。清单和标签版本变化后重新检查并重跑受影响实验。大体积图片放 `data/`。

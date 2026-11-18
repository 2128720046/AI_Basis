# 数据规范

## 来源与隔离

使用 GTSRB 官方 43 类训练集与测试集；立项记录的规模为训练 39,209、测试 12,630。正式准备数据时记录实际获取地址、时间、原压缩包 SHA256、实际样本数及异常。当前已存在本地 Kaggle 分发版，实际原始数量为训练 39,209、测试 12,630；按 track 划分并排除 8 张跨子集重复图片后为 train 31,371、val 7,830、test 12,630。现有 archive_sha256 实际为清单图片路径/哈希快照，不是原始压缩包哈希，原包来源校验仍待补齐。不得把德国标志数据上的结果写成中国道路效果。

只在官方训练集内部按原始 track 分组，生成约 80%/20% 的 train/val；固定种子见配置。同一 track 必须整体归属一个子集；track 标识应包含类别信息，避免各类内部相同编号误合并。分组同时尽量保持类别分布，所有类别须同时出现在 train 和 val。测试集沿用官方清单，不参与选型、调参、归一化统计或错误驱动修改。

## 固定文件

| 文件 | 内容 |
| --- | --- |
| `metadata/label_map.json` | 长度为 43 的列表，每项包含 `class_id`、`name_en`、`name_zh`；ID 连续为 0–42，并与官方标签核对 |
| `metadata/splits/train.csv` | 固定训练样本 |
| `metadata/splits/val.csv` | 固定验证样本 |
| `metadata/splits/test.csv` | 官方测试样本及对应真值 |
| `metadata/dataset_summary.json` | 来源、原包哈希、划分算法/版本/种子、原始及各子集数量、逐类统计、排除样本及原因 |

未准备数据前不创建空清单或虚构标签。上述小文件在准备后提交 Git，所有组员使用同一版本；更改划分是数据版本变化，相关基线必须重跑。

`dataset_summary.json` 必需字段：`source_url`、`acquired_at_utc`、`archive_sha256`、`split_algorithm`、`split_seed`、`counts`、`class_counts`、`excluded_samples`。`counts` 为 train/val/test 到数量的映射；`class_counts` 为子集到类别 ID 字符串（`"0"`–`"42"`）到数量的映射；`excluded_samples` 为排除记录列表。补充官方原始样本数、划分实际比例等信息时可增加字段。

## CSV 格式

UTF-8，固定表头：

```csv
sample_id,relative_path,label,track_id,file_sha256
```

- `sample_id`：在 train/val/test 全局唯一。
- `relative_path`：相对 `dataset.root` 的 POSIX 路径，不允许绝对路径、盘符、反斜杠或 `..`。
- `label`：0–42 的整数。所有子集使用相同标签映射。
- `track_id`：train/val 必填，建议 `<class_id>:<original_track_id>`；官方 test 无 track 时可为空。
- `file_sha256`：原始图片字节的 64 位十六进制 SHA256；跨子集相同图片哈希禁止重复。

管理工具检查 ID、路径、标签、track 和跨子集哈希重叠、43 类覆盖。它只检查清单，不能证明图片哈希真实或标签正确；数据准备器还必须核对图片存在性、解码、计算实际哈希、官方原包数量和标注。`prepare` 拷贝标签、清单和统计并保存哈希，避免后续文件变更破坏追溯。

## 预处理

具体算法见 [架构接口](ARCHITECTURE.md#图像与模型约定)，具体数值见 `configs/base.json`。训练随机增强与确定性预处理分开；val/test/predict 禁止随机增强。禁止默认水平翻转。自采照片、网络图片及非标志图片不混入官方评估，可单列演示局限性。

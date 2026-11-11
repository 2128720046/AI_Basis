# 配置索引

| 路径 | 用途 |
| --- | --- |
| `base.json` | 全组共享默认值，正式基线确认后冻结 |
| `experiments/E01.json`—`E12.json` | 实验身份、网络及相对默认值的差异 |

格式使用 JSON；递归合并字典，列表整体替换。管理工具拒绝未知键和不支持的设置，校验两基线条件、声明差异及重复实验。新增配置项需同时更新默认值、校验和 [训练规范](../docs/TRAINING.md)。

```powershell
python scripts/manage.py validate
python scripts/manage.py show --experiment E01
```

本目录不存训练日志和权重；完整配置快照由每个运行自己保存。`requirements.txt` 的版本锁定与环境快照见训练规范。

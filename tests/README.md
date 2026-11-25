# 测试索引

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

测试覆盖两个模型的共享数据清单、配置校验、运行快照、Paddle 前向反向、评估及 CPU 断点恢复；Web 部分覆盖 API 合同、上传边界、静态资源与无外部请求检查，推理使用替身以避免依赖大权重。临时合成数据只用于验证流程，不代表全量训练结果。真实清单和当前设备可按[训练指南](../docs/TRAINING.md)对两个入口运行 `--check-only` 核对。

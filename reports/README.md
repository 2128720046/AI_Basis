# 交付材料索引

存放最终 Word 报告、选定图表和答辩材料。过程日志保留在 outputs，不逐次复制到此处。

每个报告结果必须注明可追溯的实验和 run_id；以 [交付验收](../docs/DELIVERY.md) 为准。不自动生成任务总结、过程报告或大量未采用图表。

## 训练图表（2026-11-27）

- [图表与数据包](正式训练图表与数据包.zip)：8 组共 10 幅图，包含 PDF、SVG、PNG，以及逐轮指标、逐类指标和实验映射 CSV。
- [独立图件](../outputs/report_figures_20261127/figures/)；[图表清单及简要读图说明](../outputs/report_figures_20261127/data/figure_inventory.csv)；[数据来源与核验记录](../outputs/report_figures_20261127/manifest.json)。
- [绘图脚本](../outputs/report_figures_20261127/generate_figures.py)：在项目环境安装 `numpy matplotlib pillow` 后运行该脚本，可从现有日志和预测结果重新绘图，不执行训练或推理。独立解压后需用 `--root` 指定本项目路径。
- [实验报告初稿（非最终版）](人工智能基础实验报告_初版.docx)：仅供后续修改参考，尚非正式提交版本；后续成稿应以当前独立图件为准。

图中实验缩写见 `experiment_mapping.csv`；指标 CSV 使用 0–1 比例，绘图使用百分数，混淆矩阵百分比 CSV 除外。训练曲线不做平滑，虚线标记最佳验证轮次。没有多随机种子重复结果，因此未绘制误差棒或声明统计显著性。

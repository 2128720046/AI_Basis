# 应用索引

`web/` 预留给单图上传与预测展示，当前尚未实现。实现采用 FastAPI 同源托管原生 HTML/CSS/JavaScript 页面，应用只调用 `traffic_sign.inference`，复用训练确定的标签、预处理和本地权重。

前端不得自行重新实现图像处理或加载另一份标签映射。技术选型、目录、页面状态、API、安全边界和实施验收见 [Web 面板前端实现方案](../docs/ARCHITECTURE.md#web-面板前端实现方案)；演示与课程运行网址分别按 [交付验收](../docs/DELIVERY.md) 检查。

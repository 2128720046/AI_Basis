# 架构与模块接口

## 组织原则

按功能组织代码，模型负责人共享训练、评估和推理流程。当前采用一个 Python 包和一个展示应用；无需按成员拆分六套工程，也不需要服务拆分。配置放 `configs/`，固定数据索引放 `metadata/`，大文件放 `data/`、`outputs/`。

主流程：原始 GTSRB → 固定清单和标签 → 统一图像处理 → 模型 → 公共训练器 → 验证选型 → 最终测试 → 推理服务 → Web。

依赖方向：`apps`/`scripts` 调用 `traffic_sign`；`training` 调用 `data`、`models` 和配置管理；`evaluation` 调用 `data`、`models`；`inference` 复用确定性预处理和模型创建。核心包不反向导入 Web 或命令行脚本。

## 模块交接

| 模块 | 约定 |
| --- | --- |
| `data/` | 样本包含 `image`、`label`、`sample_id`；图像为 float32 CHW，标签为 int64；批次 NCHW；测试标签只用于最终评估 |
| `models/` | 接口 `build_model(config)`；输入 `[N,3,H,W]`，输出 `[N,43]` logits；不在模型内做 softmax |
| `training/` | 两模型共用训练循环、优化器创建、随机种子、日志及保存流程；配置是唯一运行参数来源 |
| `evaluation/` | eval 模式、禁用梯度，使用同一标签顺序和确定性预处理；指标定义见训练规范 |
| `inference/` | 接口 `predict_image(image, checkpoint)`；输出 `class_id`、`class_name`、`confidence`；按 checkpoint 关联的标签及预处理还原，加载前校验运行快照哈希与 best 权重 |
| `apps/web/` | 负责上传、展示与友好错误提示；不重复模型、预处理及指标逻辑 |

模型、数据加载、训练、评估和单图预测已统一使用 PaddlePaddle；本地 Web 面板已实现，课程运行网址仍未部署。模型结构分别放在 models/resnet.py、models/vgg.py，启动入口分为 scripts/resnet/ 和 scripts/vgg/，两者复用 training 公共循环。正式产物按 outputs/runs/<model>/<run_id>/ 隔离，历史小样本测试训练归档于 outputs/测试训练/<model>/<run_id>/。

## Web 面板前端实现方案

本节是 Web 面板的实现约定；本地页面与接口已按此实现并通过检查，课程运行网址仍需另行确认。首版只覆盖本地单图预测，不提供训练启动、参数修改、文件路径浏览或实验调度。

### 技术选型与目录

服务端采用 FastAPI + Uvicorn，表单解析使用 python-multipart；前端采用原生 HTML、CSS 和 JavaScript，由 FastAPI 同源托管。静态资源全部随仓库提供，不使用 CDN、前端框架、Node.js 构建、数据库或独立前端服务。这样既可直接复用 Python 推理模块，也能保证依赖安装完成后断网演示。新增依赖须在真实推理环境验证后锁定版本，不能仅凭本方案认定环境已就绪。

```text
apps/web/
├── app.py                 # 启动参数、运行白名单、API、静态文件托管
└── static/
    ├── index.html         # 语义化页面结构
    ├── styles.css         # 响应式布局与状态样式
    └── app.js             # 页面状态、API 请求和渲染
tests/
└── test_web.py            # API 合同、上传边界和静态资源检查
```

启动方式为 `python apps/web/app.py`，不传 `--run` 时自动登记 resnet18、vgg11 各自最新的 best.pdparams 运行；也可用 `--run <已完成运行目录>` 显式登记，重复传入 `--run` 可登记多个运行。默认只监听 `127.0.0.1`，每个运行目录须指向正式 `outputs/runs/<model>/<run_id>/`，且状态为 completed、配置与 best 权重校验通过。服务端将运行目录映射为不可变的 `run_id` 白名单；前端不能提交任意文件系统路径。模型实例的加载与复用封装在 `traffic_sign.inference`，Web 层不直接调用 Paddle、不复制预处理或标签映射。首版按单机单用户、单 Uvicorn worker 设计，推理串行执行，不引入任务队列。

### 页面布局与交互

页面为单页双栏布局，窄屏改为单栏，不设置外部字体或图标依赖：

1. 页头显示项目名和“本地单图预测”说明，不展示未经验证的在线状态或指标。
2. 左侧为操作区：运行选择器、支持点击和拖放的单图上传区（选择图片后在同一区域内展示原图，再次点击可重新选择）、文件名与大小；面板标题右侧为 ↻ 重置按钮。运行选项显示模型名、run_id 和 best_epoch；有多个运行时，默认使用启动参数中的第一个。
3. 右侧为结果区：预测前显示空状态，空状态中央的播放键用于开始预测；成功后显示 class_id、中文类别名和置信度（置信度条按低于 60%、60%–85%、不低于 85% 分别使用红、黄、绿指示灯色），并显示本次 run_id、模型名、best_epoch 及可用的验证集 Accuracy/Macro-F1，右下角提供重新预测按钮。验证指标来自运行摘要，缺失时显示“未记录”，不得用 0 补齐。单图 confidence 按 `[0,1]` 转换为百分比，名称固定为“置信度”，不得表述为本次预测的准确率。
4. 错误使用页面内 alert 区域展示，保留已选运行和图片以便重试；服务端异常堆栈、权重绝对路径和内部配置不进入页面。

`app.js` 只维护一个页面状态对象，状态为 `loading → idle → ready → predicting → success | error`；初始化失败直接进入 error。选择文件并完成前端预检后进入 ready，只有 ready/success/error 且同时存在运行和文件时才允许预测。预测中禁用预测按钮并显示“预测中”，不伪造推理进度；此时更换运行或文件会作废当前请求并进入 ready，重置则恢复 idle 并清空结果。

运行或文件发生变化时作废旧请求，使用请求序号和 AbortController 防止较慢的旧响应覆盖新选择；重置或替换预览时释放旧 Object URL。重复点击、拖放多个文件和成功后的再次预测都必须有确定行为。前端以 textContent 渲染文件名、标签和错误，不把服务端文本拼入 innerHTML。

### 前后端接口

所有接口使用同源 `/api` 路径，不配置跨域访问。JSON 中的指标与置信度使用有限数值，禁止 NaN/Infinity。

| 接口 | 请求 | 成功响应与用途 |
| --- | --- | --- |
| `GET /api/bootstrap` | 无 | `models` 为已登记运行列表，每项含 `run_id`、`model_name`、`best_epoch`、`val_accuracy`、`val_macro_f1`；`upload` 含 `accept` 和 `max_bytes`。页面据此生成运行选项和上传约束，不在 JavaScript 中另存模型清单 |
| `POST /api/predict` | multipart/form-data：`run_id`、单文件 `file` | 返回 `run_id`、`model_name`、`class_id`、`class_name`、`confidence`，字段与 `traffic_sign.inference.predict_image` 一致并补充运行标识 |

首版 accept 为 `image/png`、`image/jpeg`，max_bytes 初始为 10 MiB，由服务端配置并通过 bootstrap 下发。前端预检只用于及时提示；服务端必须再次限制实际读取字节数，并用 Pillow 完整解码、转换为 RGB 后交给共享推理接口。扩展名或 MIME 不能代替内容校验。上传图片只在请求内存中处理，默认不写盘、不建立历史记录。

错误响应统一为 `{"error":{"code":"...","message":"..."}}`，message 是可直接展示的中文说明：

| 场景 | HTTP 状态与 code |
| --- | --- |
| 文件为空、损坏、不是有效图片或参数缺失 | 400，`invalid_image` 或 `invalid_request` |
| 未登记 run_id | 400，`unknown_run` |
| 超过大小限制 | 413，`upload_too_large` |
| 不支持的图片类型 | 415，`unsupported_media_type` |
| 权重或推理环境不可用 | 503，`inference_unavailable` |
| 未预期异常 | 500，`internal_error`；详细堆栈仅写服务端日志 |

前端同时处理非 JSON 响应、网络中断和请求被作废，不假设所有错误都来自 FastAPI 默认响应。预测按钮的一次有效操作只发送一个请求。

### 样式与可访问性

使用 CSS Grid/Flexbox 和仓库内 CSS 变量统一颜色、间距与圆角；宽屏两栏、窄屏单栏，图片使用 `object-fit: contain`，长 run_id 可换行。上传区使用真实 file input 和 label 支持键盘，拖放只是增强操作。结果与错误区域使用 `aria-live`，置信度条提供文本值，焦点状态清晰，颜色不是成功或失败的唯一提示。首版支持当前课程演示浏览器的最新版即可，不增加旧浏览器兼容层。

### 实施顺序与验收

1. 先完成共享 `predict_image` 并用同一图片核对命令行推理结果，再实现运行白名单和两个 API；使用替身推理函数完成 Web 单元测试，避免测试依赖真实大权重。
2. 完成静态页面和全部状态，再接真实 API；先验证 PNG/JPEG、两个已登记运行和断网，再验证空文件、伪装图片、超限文件、未知 run_id、模型加载失败及重复提交。
3. 在浏览器实际走通“选择运行 → 选择图片 → 预览 → 预测 → 切换运行/图片 → 重置”，确认旧响应不会覆盖新结果，控制台无未处理异常，页面无任何外部网络请求。
4. 检查键盘操作、窄屏布局、中文错误和置信度显示；使用多张已核验图片比较 Web 与共享推理输出，一致后才更新 [交付验收](DELIVERY.md) 的展示状态。

提交前运行 `python -m unittest discover -s tests -v` 和 `git diff --check`。课程运行网址若需监听非回环地址或部署到外部机器，须另行确认网络、依赖和交付方式；本地首版不加入登录、公网上传或自动开放跨域。

## 图像与模型约定

RGB；等比例缩放后居中填充。目标尺寸读取配置，缩放比例取目标宽高约束的较小值，缩放尺寸按 `floor(x + 0.5)` 并限制在 `[1,目标尺寸]`；奇数填充差值分配到右侧或下侧。使用 bilinear 插值，填充在归一化前完成。像素先乘 `1/255`，再按通道 `(x-mean)/std`。确定性逻辑在验证、测试、预测中完全复用。

增强仅训练启用，顺序为：RGB → 等比缩放/填充 → 亮度 → 对比度 → 旋转 → 随机高斯模糊 → 归一化 → CHW。启用时亮度和对比度系数均匀采样于 `[1-a,1+a]`，旋转角度均匀采样于 `[-d,d]`，采用配置填充值；模糊按配置概率执行，半径为配置值。实现后在环境锁定时记录图像库版本。

VGG11 保留卷积主体；初始分类头约定为自适应池化 `1×1` → Flatten → Linear(512,256) → ReLU → Dropout(0.5) → Linear(256,43)。ResNet18 默认保留标准卷积主体，最终全连接层改为 43 类。`model.resnet_stem_pool_stride` 默认为 `2`，只允许 ResNet18 显式设为 `1` 做前端下采样对照；池化窗口 `3×3`、填充 `1` 和其余网络不变。新运行在配置快照中保存该设置，评估和恢复按快照重建模型；旧快照缺少该字段时仍使用标准步幅 `2`，不改写旧快照。实际网络和参数量见运行中的模型摘要。两者默认 `pretrained=false`，不自动下载权重。

## 当前可执行入口

`scripts/manage.py` 是管理工具入口，调用 `traffic_sign.config`、`traffic_sign.data.manifests` 和 `traffic_sign.run_management`。训练入口见 [脚本索引](../scripts/README.md)，评估入口为 traffic_sign.evaluation.evaluate，单图预测入口为 `python -m traffic_sign.inference --run <运行目录> --image <图片>`。数据加载实际返回 (image, label, sample_id) 元组。

阶段配置经 runtime.py 校验并保存选中输入快照；checkpoints.py 管理原子完整断点及哈希，train.py 执行保存/恢复和绘制曲线。数据加载使用按轮次确定排列的 BatchSampler、按样本确定增强种子，训练器按步重建 Paddle 随机种子，协议为 per_step_seed_v1。恢复新建子运行并保留父链，训练模型实现不处理日志或断点。详见训练规范。

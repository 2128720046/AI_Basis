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
| `inference/` | 计划接口 `predict_image(image, checkpoint)`；输出 `class_id`、`class_name`、`confidence`；按 checkpoint 关联的标签及预处理还原 |
| `apps/web/` | 负责上传、展示与友好错误提示；不重复模型、预处理及指标逻辑 |

模型、数据加载、训练和评估已统一使用 PaddlePaddle；单图预测函数和 Web 仍待实现。模型结构分别放在 models/resnet.py、models/vgg.py，启动入口分为 scripts/resnet/ 和 scripts/vgg/，两者复用 training 公共循环。正式产物按 outputs/runs/<model>/<run_id>/ 隔离，历史小样本测试训练归档于 outputs/测试训练/<model>/<run_id>/。

## 图像与模型约定

RGB；等比例缩放后居中填充。目标尺寸读取配置，缩放比例取目标宽高约束的较小值，缩放尺寸按 `floor(x + 0.5)` 并限制在 `[1,目标尺寸]`；奇数填充差值分配到右侧或下侧。使用 bilinear 插值，填充在归一化前完成。像素先乘 `1/255`，再按通道 `(x-mean)/std`。确定性逻辑在验证、测试、预测中完全复用。

增强仅训练启用，顺序为：RGB → 等比缩放/填充 → 亮度 → 对比度 → 旋转 → 随机高斯模糊 → 归一化 → CHW。启用时亮度和对比度系数均匀采样于 `[1-a,1+a]`，旋转角度均匀采样于 `[-d,d]`，采用配置填充值；模糊按配置概率执行，半径为配置值。实现后在环境锁定时记录图像库版本。

VGG11 保留卷积主体；初始分类头约定为自适应池化 `1×1` → Flatten → Linear(512,256) → ReLU → Dropout(0.5) → Linear(256,43)。ResNet18 默认保留标准卷积主体，最终全连接层改为 43 类。`model.resnet_stem_pool_stride` 默认为 `2`，只允许 ResNet18 显式设为 `1` 做前端下采样对照；池化窗口 `3×3`、填充 `1` 和其余网络不变。新运行在配置快照中保存该设置，评估和恢复按快照重建模型；旧快照缺少该字段时仍使用标准步幅 `2`，不改写旧快照。实际网络和参数量见运行中的模型摘要。两者默认 `pretrained=false`，不自动下载权重。

## 当前可执行入口

`scripts/manage.py` 是管理工具入口，调用 `traffic_sign.config`、`traffic_sign.data.manifests` 和 `traffic_sign.run_management`。训练入口见 [脚本索引](../scripts/README.md)，评估入口为 traffic_sign.evaluation.evaluate；单图预测入口待实现。数据加载实际返回 (image, label, sample_id) 元组。

阶段配置经 runtime.py 校验并保存选中输入快照；checkpoints.py 管理原子完整断点及哈希，train.py 执行保存/恢复和绘制曲线。数据加载使用按轮次确定排列的 BatchSampler、按样本确定增强种子，训练器按步重建 Paddle 随机种子，协议为 per_step_seed_v1。恢复新建子运行并保留父链，训练模型实现不处理日志或断点。详见训练规范。

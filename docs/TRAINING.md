# 训练与实验规范

本文件是训练条件、日志、权重和运行管理的唯一规范。当前已实现配置检查、数据清单检查、运行准备与索引汇总，以及基于 PyTorch 的训练/评估脚本；恢复训练、运行目录自动串联与正式 12 组实验仍待补齐。PaddlePaddle 相关环境要求作为后续迁移方向保留。

## 配置来源与冻结

每个实验由 `configs/base.json` 与 `configs/experiments/E??.json` 递归合并。差异文件只写变化项；未知键、错误类型、不支持设置和未声明的实验差异应报错。禁止在代码、Notebook、命令行中隐式覆盖训练参数。机器路径和设备调整也要写入共享配置或单列实验文件并保存最终快照，不使用未追踪的个人训练默认值。

数据路径相对仓库根目录；每次运行固化完整配置与 SHA256。配置检查不等于设备验证。正式实验以运行目录的快照为准，之后修改默认配置不能追溯改变旧结果。

配置哈希按 UTF-8、键排序、无额外空白的 JSON 规范化计算；输入文件和权重哈希按原始字节计算。不得直接用带缩进配置文件的字节哈希代替配置规范化哈希。

### 必须统一的设置

| 类别 | 必须明确的配置 | 当前基线 |
| --- | --- | --- |
| 数据 | 数据版本、43 类标签、固定清单、分组方式、划分种子 | GTSRB，track 分组，约 8:2；具体数据快照在准备时记录 |
| 图像 | 颜色、尺寸、缩放/填充、插值、像素缩放、mean/std | RGB，96×96，letterbox，bilinear，黑色填充，1/255，mean/std 均为 0.5 |
| 增强 | 开关、操作顺序、概率和强度 | 基线关闭；不允许水平翻转；增强具体参数仍写入默认配置 |
| 网络 | 结构名、分类头、类别数、是否预训练 | VGG11/ResNet18，43 类，从头训练；轻量 VGG 头见架构文档 |
| 初始化 | Python/NumPy/Paddle/数据加载随机种子、确定性开关 | 种子 20261109，deterministic=true；实际确定性支持需试跑验证 |
| 训练量 | Epoch、batch、累积步数、drop_last、早停 | 20、32、1、false、false |
| 优化 | 优化器、LR、weight decay、betas/epsilon 或 momentum、调度 | AdamW，LR=0.001，WD=0.0001，betas=(0.9,0.999)，epsilon=1e-8，无调度 |
| 损失 | 损失类型、平滑、类别权重、聚合方式 | 交叉熵，平滑 0，无类别权重；按真实样本数聚合 |
| 执行 | 精度、梯度裁剪、workers、shuffle、设备 | FP32，无裁剪，workers=0，训练 shuffle=true，默认 gpu:0 |
| 验证 | 验证频率、预处理、指标、选优与并列规则 | 每 Epoch 完整验证，val_accuracy 优先，val_macro_f1 次之，再并列保留更早 Epoch |
| 保存 | step 日志间隔、checkpoint 间隔、输出位置 | 每 50 step 及 Epoch 最后一步记录；每 Epoch 存 last；改进时存 best |

`num_workers=0` 是便于跨平台启动和复现的初始值，不代表最佳吞吐。环境、种子相同也不能直接保证不同硬件上的逐位相同结果，实际限制写入环境或运行备注。

优化器参数都显式保存在配置中：AdamW 使用 betas/epsilon，SGD 使用 momentum，均采用配置中的 LR 和 WD。E07/E08 保持 LR=0.001，以优化器为主要变化；SGD 若收敛不足，另建实验，不偷偷改 LR。优化器实现的正则化语义可能不同，报告解释实际设置，不将全部差异简单归因于网络结构。

### 初始实验矩阵

| 实验 | 模型 | 相对各自基线的变化 |
| --- | --- | --- |
| E01 / E02 | VGG11 / ResNet18 | 共享默认值，仅网络不同 |
| E03 / E05 | VGG11 / ResNet18 | LR=0.0003 |
| E04 / E06 | VGG11 / ResNet18 | LR=0.003 |
| E07 / E08 | VGG11 / ResNet18 | 优化器改 SGD，momentum=0.9 |
| E09 / E10 | VGG11 / ResNet18 | 开启相同亮度、对比度、轻微旋转和模糊增强 |
| E11 / E12 | VGG11 / ResNet18 | 输入改 128×128 |

原立项矩阵中“关闭增强”调整为“开启增强”，以匹配先不增强的基线。`experiment.changed_factors` 必须与实际差异一致。两基线之间只允许模型名不同；每组调参对应自己的模型基线。重复配置不计为新调参。

## 环境与首次试跑

1. 在实际训练设备选择一种 PaddlePaddle 发行包，明确 Python、Paddle、NumPy、Pillow、pandas、scikit-learn、Matplotlib 的版本；选择 CPU/GPU 包前核实官方安装兼容要求。
2. 实现两个模型后各跑一次小样本前向、反向、保存与重载，再各试跑 1 Epoch，记录耗时、峰值显存和有效 batch。
3. 确认后将直接依赖精确版本写入 `requirements.txt`；完整环境快照放运行目录，不把个人环境中的全部包灌入共享依赖文件。GPU 驱动、CUDA/cuDNN 和设备型号写入 `environment.json`。
4. 如果 OOM，结束本次运行并标记失败；调整 batch 或尺寸后创建新运行。改变共同训练条件时更新两个模型基线，不将不同 batch/精度/尺寸的结果写成同条件比较。

目前 `requirements.txt` 仅说明待锁定，不能据此声称已安装训练环境；管理工具不安装训练包、不自动下载数据、不启动训练。

## 每次运行必须保存的内容

每次尝试单独建目录，命名为 `E02_<UTC时间>_<随机短码>`。时间字段使用带时区的 ISO 8601 UTC；团队展示时可转换为上海时间。输出目录不能复用，失败也保留。

```text
outputs/runs/<run_id>/
├── config.resolved.json       # 真正执行的完整参数
├── inputs/                    # 标签、清单、数据统计的固定副本
├── provenance.json            # 配置/输入哈希、代码版本、工作区差异
├── environment.json           # Python、系统、库版本；训练器补充GPU/CUDA
├── run.json                   # 负责人、实验、状态、时间、错误、父运行
├── events.jsonl               # 状态变化、中断、恢复、告警
├── console.log                # 训练标准输出和异常堆栈
├── metrics_steps.csv          # 采样的批次训练指标
├── metrics_epochs.csv         # 每轮完整训练/验证指标
├── summary.json               # 最佳轮次、耗时、选优结果与产物索引
├── checkpoints/
│   ├── best.pdparams          # 最佳验证模型参数
│   ├── last.pdparams          # 最近完整Epoch的模型参数
│   └── last.state.pkl         # 优化器、调度、随机状态等；仅加载可信来源
└── evaluation/                # 验证评估；最终测试仅对选定运行生成
```

当前 `prepare` 只生成前六项中的准备记录（含 `events.jsonl`），不预先创建空日志、空权重或假 summary。其余内容由未来训练器在实际运行时生成。

### 日志与单位

| 文件 | 必需字段及用途 |
| --- | --- |
| `metrics_steps.csv` | `timestamp_utc,epoch,global_step,batch_size,loss,accuracy,learning_rate,step_seconds,samples_per_second,gpu_memory_mb`；观察收敛、吞吐和性能瓶颈 |
| `metrics_epochs.csv` | `epoch,global_step,train_samples,val_samples,train_loss,train_accuracy,val_loss,val_accuracy,val_macro_precision,val_macro_recall,val_macro_f1,learning_rate,train_seconds,val_seconds,elapsed_seconds,peak_gpu_memory_mb,is_best`；绘制曲线、选择模型、比较耗时 |
| `summary.json` | `schema_version,run_id,status,best_epoch,best_metrics,completed_epochs,elapsed_seconds,total_train_samples_seen,parameter_count,best_checkpoint_sha256,last_checkpoint_sha256,parent_run_id,artifacts`；汇总结果及权重关联 |
| `events.jsonl` | 每条含 `timestamp_utc,event,details`，记录启动、暂停/异常、恢复来源、配置检查、best 更新、完成等事件 |
| `console.log` | 启动参数摘要、模型结构摘要、设备信息、告警、异常堆栈；不得写凭据和整批图片像素 |

Epoch 和 global_step 从 1 开始，global_step 是优化器更新次数；如果引入梯度累积，需额外区分微批次。Accuracy 和所有 P/R/F1 均用 `[0,1]` 数值，报告中再转换百分比；时间用秒，显存用 MiB（字段沿用 `_mb`，实际单位写入环境）；CPU 无显存时记空值，不写 0 假装测得。

训练 loss 和 accuracy 按实际样本数汇总，不能直接平均不等大小 batch。验证每轮遍历完整验证集，固定 43 类计算 macro 指标，零分母记 0，并保存每类 support；val 不 shuffle、不 drop_last。step 指标是日志间隔内的样本加权值，不替代 Epoch 指标。

每轮结束及时 flush 指标和状态。遇到 NaN/Inf、空数据、标签越界、缺失权重、预处理不匹配等错误必须失败退出，保留已写日志，不能跳过错误后标 completed。

## 权重与运行生命周期

状态为 `prepared → running → completed | failed | interrupted`。准备完成仅表示输入已检查和快照已保存；正式训练启动前还要验证图片、依赖、设备、前向反向和记录器连接。

- 每 Epoch 结束先保存最近完整状态，再落盘该 Epoch 指标。临时文件写完后原子替换，避免半写文件被当作有效 checkpoint。
- best 按验证 Accuracy、Macro-F1 的字典序比较；严格都相同则保留更早 Epoch。不得用测试指标选 best。
- `last.state.pkl` 至少保存模型对应校验、优化器/调度器状态、已完成 Epoch、global_step、当前 best、Python/NumPy/Paddle 及 GPU 随机状态、采样器状态、配置和输入哈希。损失缩放器仅在将来正式支持 AMP 后记录。
- 仅承诺 Epoch 边界恢复。中途 batch 中断从最近完整 Epoch 恢复；仅加载 `best.pdparams` 不算恢复训练。
- 恢复另建子运行，记录 `parent_run_id`、父状态路径及哈希；使用父运行配置快照和输入副本。科学设置不变，设备或路径变化需记录。子运行日志从父 Epoch 后开始，汇总时明确父子链，不把重复 Epoch 拼接两次。
- 每个运行独占目录；同一 GPU 默认只安排一个正式训练任务。并行运行使用不同目录和明确设备，禁止多个进程同时写一个 run。
- 正常完成需达到配置 Epoch 数且 mandatory 日志、summary、best/last 权重完整可加载。手动停止记 interrupted；异常记 failed。当前管理工具不会自动推进训练状态或宣告训练完成。

`run.json` 的 `started_at_utc` 在真正进入训练后写入，`finished_at_utc` 在终态写入。异常原因写 `error`；遗留 running 状态需核实进程后记录中断事件，不能直接改为 completed。`summary.status` 与 `run.status` 必须一致。

## 代码与数据追溯

正式可比较实验要求已提交的源码与配置；`provenance.json` 保存 commit、dirty 状态、已追踪差异和未追踪文件列表。当前 `prepare` 要求干净的源码工作区；结果索引和最终报告更新不影响源码干净判断。只检查运行准备到真正启动之间也没有修改代码。

配置、标签、三份清单和数据统计均保存 SHA256 及副本。统计文件还需记录原始数据来源与哈希。环境记录为实测，缺失的训练库记录为 null，不能写成已安装。

## 评估与报告数据

验证选型使用同一数据版本、训练预算与预处理；预训练实验单列，不能并入从头训练结构对比。重复种子统计单列均值和标准差，不伪装成新的参数调整。失败、不完整和重复设置不计为有效 10 次调参。

最终模型选定并冻结后运行官方测试。若已经看过测试结果后又调整模型，必须如实披露，不能仍称其为未使用测试集的独立评估。

评估目录至少保存：

- `metrics.json`：split、样本数、Accuracy、Macro-P/R/F1、配置/数据/权重哈希。
- `per_class.csv`：43 类的 ID、名称、Precision、Recall、F1、support。
- `predictions.csv`：sample_id、true_id、pred_id、confidence、43 类概率；能重新计算指标。
- `confusion_matrix.csv` 与对应图：真实类别为行、预测为列，记录标签顺序；原始计数与归一化图明确区分。
- `errors.csv` 与精选错例图：真值、预测、置信度、来源样本和分析备注；不只保存看起来有利的图片。
- 根据 Epoch 日志生成 Loss/Accuracy 曲线；图表注明实验/run_id，两个模型对比表使用相同指标定义。

精简的共享结果写 `experiments/results.csv`，原始记录保留在运行目录。`summarize` 只是读取已有状态和 summary 生成本地索引，不核验真实训练完成，不自动把结果写进团队精选表。报告和共享权重发布前按 `docs/DELIVERY.md` 验收。

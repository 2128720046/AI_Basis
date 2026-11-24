# 根据训练效果调整超参与运行规范

本文件是训练规划、动态调参方法、运行记录与断点恢复的唯一说明。使用 PaddlePaddle 训练 VGG11 和 ResNet18；根据已完成运行的验证结果决定下一次尝试，不预先安排固定编号、固定轮数阶梯或整套超参组合。目录索引只负责导航，项目目标见 [项目共识](PROJECT.md)，实现边界见 [架构接口](ARCHITECTURE.md)。

## 当前起点与决策边界

VGG11 和 ResNet18 的正式训练从头开始，均使用 [固定训练清单](../metadata/splits/train.csv) 的全部 31,371 张图，不抽取子集。验证集固定为 7,830 张，官方测试集留到模型冻结后。对比前核对两次运行的 `inputs/train.csv` 和 `inputs/val.csv` 哈希应分别一致。6000 张 ResNet18 运行归档为“测试训练”，仅作流程检查和观察参考。

每次运行开始时固定本次配置，以便复现；完成或结束本次尝试后，可以根据结果修改共享参数或提供覆盖配置，再新建运行。动态调整指运行之间有依据地调整，不代表训练器会自动搜索超参，或允许在运行中修改配置文件来改变本次计算。

以下规则持续有效：固定数据版本、43 类标签和 train/val/test 划分；训练使用固定训练清单全量；每轮完整验证；官方测试集只用于最终冻结模型的评估。不能为提高指标更换验证集、删除困难样本或用测试结果调参。图像处理和数据约束见 [数据规范](DATA.md)。

## 先看哪些证据

每次尝试结束或暂停分析时，先查看运行状态与日志，再结合以下信息判断，而不是只看最高 Accuracy：

| 证据 | 用途 |
| --- | --- |
| `training_curves.png` | 同时观察训练/验证 Loss、Accuracy 和验证 Macro-F1 的趋势与差距 |
| `metrics_history.csv` | 核对完整逐轮记录，确认趋势是否持续、最佳轮是否早于最后一轮；恢复历史已去重 |
| `validation_per_class_history.json` | 查看哪些类别 Recall/F1 较弱，避免总体 Accuracy 掩盖少数类问题 |
| `metrics_steps.csv`、`console.log` | 观察批次波动、NaN/Inf、吞吐和异常；不能用批次指标替代整轮验证 |
| `config.resolved.json`、`inputs/`、`environment.json` | 确认实际参数、所选样本、预处理与环境，排除比较条件变化 |

不要根据单个波动点宣布收敛或过拟合。小样本探索只提供方向，不能直接证明全量训练或实际道路场景的效果。训练指标来自训练模式和训练时输入，验证来自评估模式，开启增强或存在 Dropout/BatchNorm 时，两条曲线的差异也要结合这些因素解释。

## 如何决定下一次尝试

下表提供候选方向，不规定必须执行的顺序、数值或自动判断阈值。先写出本次观察和一个主要假设，再选择能检验该假设的改动。

| 实际现象 | 先核对 | 可选择的下一步 |
| --- | --- | --- |
| 训练和验证 Loss 仍下降，验证 Accuracy/F1 持续改善 | 改善是否持续、剩余时间预算是否足够 | 在相同全量数据上比较增加轮数 |
| 训练持续改善，验证 Loss 回升或验证指标持续走低 | 最佳验证轮、训练与验证差距、类别表现 | 比较适度增强或 weight decay；优先保留验证最佳权重，不只延长训练 |
| 训练和验证都较差且基本停滞 | 图片/标签、归一化、梯度与优化器是否正常，学习率是否不合适 | 先修复输入或实现问题；确认正常后再比较学习率、训练预算或优化器 |
| Loss 大幅振荡或指标不稳定 | 批次日志、学习率、样本量、类别分布；是否发生数值异常 | 优先比较更低学习率；必要时单独比较 batch，记录吞吐和更新步数变化；NaN/Inf 必须先排查 |
| 总体 Accuracy 提高但 Macro-F1 或部分类型仍差 | 类别 support、逐类 Recall/F1 和错误样本 | 分析少数类和相似类别；比较适度增强，不擅自改变固定划分或标签 |
| 训练耗时或内存不合适 | 实测训练/验证耗时、线程、batch 与输入尺寸 | 先调整执行资源；如改变 batch 或尺寸，单列运行并说明比较条件变化；正式训练仍使用全量 |
| 连续多次合理调整都没有可靠收益 | 是否只有单次偶然差异、是否已过度围绕验证集试探 | 复核已选候选，必要时做重复种子验证或停止探索，整理证据后再决定是否扩展方法 |

学习率、优化器及其 momentum/betas/weight decay 需要结合起来解释，切换优化器不要求机械沿用相同学习率。输入尺寸和 batch 既影响效果也影响资源消耗，不预设某个尺寸或 batch 必然更好。改变随机种子属于复现/稳健性检查，不能伪装为新的超参改进。

每次优先比较一个主要因素；联动修改时列出各项改动。用同一份全量训练清单和验证集比较学习参数。若要比较模型结构，控制输入预处理与训练预算；各自调优后的比较则披露超参差异。

停止或继续尝试均根据收益、稳定性和可用时间决定，没有必须走完的训练阶段。报告需要的结果数量与质量按项目目标验收，不能用未执行的参数组合或重复运行凑数。

## 怎样把决定落实为配置和记录

[共享配置](../configs/base.json) 提供两个模型的初始参数；各模型入口选定对应结构。需要单独调参时，`--config <覆盖配置.json>` 可覆盖 `training`、`preprocess`、`runtime` 的受支持设置，以及 ResNet18 的 `model.resnet_stem_pool_stride`（见[架构接口](ARCHITECTURE.md#图像与模型约定)）；不能覆盖固定清单、缩减训练集或指定产物目录。

当前全量训练起点为 10 轮、batch=32、96×96、AdamW、LR=0.001、无增强和 CPU 8 线程。以后根据实际验证曲线调整这些参数，不把它们当作固定要求。

当前调整参数或总轮数后新建的运行从头训练；已完成运行追加轮数、从候选权重微调等能力尚未实现。上表中的增加轮数是下一次比较的方向，不能通过修改父快照或用 `--resume` 给已完成运行追加训练。

当前实现支持恒定学习率、AdamW/SGD、FP32、无早停和无梯度累积；批次断点恢复仅验收 CPU、workers=0。学习率调度、自动早停、类别加权等如成为分析后的需要，应先实现并验证，再写入运行配置，不能仅在文档宣称可用。预处理支持范围见 [架构接口](ARCHITECTURE.md)。

每次分析只需在现有平台 Issue 中记录参考 run_id、观察依据、待检验假设、准备改变的参数和结论；实际参数以运行快照为准。筛选出的结果写入 `experiments/results.csv`，未筛选运行保存在 `outputs/`。不为每次尝试创建规划文档、训练报告或另一份参数总表。

每次启动保存完整配置、输入、源码和环境快照；修改文件不能追溯改变历史运行。配置哈希使用 UTF-8、键排序、无额外空白的 JSON 规范化内容计算；清单与权重按文件字节计算 SHA256。

## 当前训练入口与产物位置

在项目根目录，使用已经按 `requirements.txt` 安装依赖的环境执行：

```powershell
# 检查本次配置和清单，不创建运行，不开始训练
.venv\Scripts\python.exe scripts/resnet/train.py --owner HCJ --check-only
# 检查通过后，单独执行本条开始本次训练
.venv\Scripts\python.exe scripts/resnet/train.py --owner HCJ
```

`--check-only` 检查配置、固定清单和设备，并显示训练样本数、验证样本数和训练清单 SHA256。VGG11 使用 `scripts/vgg/train.py --owner <负责人>`，同样可加 `--check-only`；两者应显示相同的训练清单哈希。实际启动会进一步核验训练与验证图片的哈希及解码，再从头训练。

| 目录 | 职责 |
| --- | --- |
| `outputs/runs/<model>/<run_id>/` | 从头全量训练及其断点恢复运行，含配置、清单、权重、日志和曲线 |
| `outputs/测试训练/<model>/<run_id>/` | 历史小样本测试训练，仅用于回顾验证结果，不进入正式运行索引或官方测试评估 |

两个入口共用训练器。运行会记录工作区状态和文件哈希；整理正式对比和提交报告时，以已提交、可追溯版本为准。

日志与断点间隔读取本次配置；当前配置每 10 批打印训练进度、每 50 批保存断点，每轮完整验证并更新曲线。锁屏不暂停计算，睡眠或关机不能继续计算。训练结果与已验收范围见 [交付验收](DELIVERY.md)。

## CPU 断点续训

```powershell
.venv\Scripts\python.exe scripts/resnet/train.py --resume outputs/runs/resnet18/<中断运行目录名> --owner HCJ
```

恢复参数必须使用实际运行目录，不能用单个 best.pdparams。读取父配置和输入快照、最近完整检查点，新建同级子运行并记录 parent_run_id、父路径、检查点哈希；父目录、日志及历史权重保持原样。不要同时传入 `--config`。硬退出遗留 running 状态也能恢复，但先尝试取得操作系统进程锁，原进程仍活跃时拒绝恢复。恢复后若再次中断，对最新子运行使用同一命令。完成的运行拒绝继续；调整学习参数或轮数需新建全量运行。

完整检查点采用临时目录写入模型、优化器及训练状态，再原子更新 checkpoints/latest.json；指针保留最近两份已提交目录。恢复检查各文件哈希及状态一致性，损坏时明确报错，不静默从未知权重开始。需要退回上一份已提交断点时，在恢复命令加 `--resume-point previous`，仍会校验其哈希并创建子运行。写入失败时原指针仍可用。每次保存自动清理更旧的滚动断点，仅保留最近两份；epoch_XXX.pdparams 逐轮权重长期保留。父运行不清理。根目录的 best/last 别名便于评估，恢复以完整提交目录为准，不依赖别名更新是否完成。

保存状态包括优化器、当前轮和批次游标、已完成轮数、global_step、样本累计和当前轮加权统计、best、完整 Epoch/逐类指标历史、Python/NumPy 随机状态、配置/输入/权重哈希及环境信息。CPU 的 Paddle GeneratorState 无法直接序列化，因此新训练采用 per_step_seed_v1：每轮样本排列由种子和轮次决定，增强由种子/轮次/样本索引决定，模型随机数由种子/轮次/批次决定。恢复直接从批次游标开始，无需重新加载已跳过样本；断点后尚未保存的约 50 步以内需要重算（写盘失败时以最近成功断点为准）。此规则适用于连续和恢复运行，旧版 state_serialized=false、resume_supported=false 试跑不能精确续训。

命令行启动在导入 Paddle/NumPy 前按实际配置设置 OMP、MKL、OpenBLAS 和 Paddle 的原生线程池，线程环境写入 environment.json；从同一 Python 会话手动 import 后再训练不作为独立进程验收入口。当前恢复验收范围是相同 Python/Paddle/NumPy/Pillow、同平台、CPU 线程数和 workers=0。恢复会拒绝训练源码或依赖变化；可调整配置供下一次实验使用，恢复本次仍以父快照为准。验证中断从已保存的训练结束状态重新做本轮完整验证，避免混入不完整验证指标。网络断开不影响本地计算；关闭终端可能终止进程，此时需重新执行恢复命令，不承诺终端关闭后进程仍运行。

metrics_epochs.csv 只含本进程新完成的轮次；metrics_history.csv 与曲线使用断点内的已提交历史加当前轮次，不重复拼接父日志中未提交的记录。步骤日志为当前子运行实际执行部分，恢复可能重算父日志中断点后尚未提交的步骤，不应直接拼接父子步骤表。summary 的轮数、样本曝光和 elapsed_seconds 按已恢复进度累计，session_elapsed_seconds 仅当前进程，不含离线等待；父目录中的早期逐轮权重仍通过父子链追溯。

GPU 断点恢复、GPU 显存/CPU 内存监测及精选错例图未验收；显存空字段不代表实测为零。实际运行完成情况见 [交付验收](DELIVERY.md)，不能用配置文件的存在代替训练结果。

## 每次运行必须保存的内容

每次尝试由程序生成独立 run_id，包含运行标识、UTC 时间和随机短码；它只用于追溯，不代表预定训练顺序。时间字段使用带时区的 ISO 8601 UTC；团队展示时可转换为上海时间。输出目录不能复用，失败也保留。

```text
outputs/runs/<model>/<run_id>/
├── config.resolved.json       # 真正执行的完整参数
├── inputs/                    # 标签、清单、数据统计的固定副本
├── provenance.json            # 配置/输入哈希、代码版本、工作区差异
├── environment.json           # Python、系统、库版本；训练器补充GPU/CUDA
├── run.json                   # 负责人、实验、状态、时间、错误、父运行
├── events.jsonl               # 状态变化、中断、恢复、告警
├── console.log                # 训练标准输出和异常堆栈
├── metrics_steps.csv          # 采样的批次训练指标
├── metrics_epochs.csv         # 本次进程新完成的轮次
├── metrics_history.csv        # 父子链已提交轮次历史，不重复
├── training_curves.png        # 每轮更新 Loss/Accuracy/Macro-F1 曲线
├── summary.json               # 最佳轮次、耗时、选优结果与产物索引
├── checkpoints/
│   ├── best.pdparams          # 最佳验证模型参数
│   ├── last.pdparams          # 最近已提交批次的模型参数
│   ├── last.state.pkl         # 便于查看的状态别名；仅加载可信来源
│   ├── latest.json            # 最近两份完整断点的原子提交指针
│   ├── step_<步数>_<短码>/    # 完整权重、best副本、优化器与游标
│   └── epoch_XXX.pdparams     # 每轮权重，父运行中的历史继续保留
└── evaluation/                # 验证评估；最终测试仅对选定运行生成
```

训练入口先写入配置和输入快照，再启动训练；中断后使用 `--resume` 继续对应运行。

### 日志与单位

| 文件 | 必需字段及用途 |
| --- | --- |
| `metrics_steps.csv` | `timestamp_utc,epoch,global_step,batch_size,loss,accuracy,learning_rate,step_seconds,samples_per_second,gpu_memory_mb`；观察收敛、吞吐和性能瓶颈 |
| `metrics_epochs.csv` | `epoch,global_step,train_samples,val_samples,train_loss,train_accuracy,val_loss,val_accuracy,val_macro_precision,val_macro_recall,val_macro_f1,learning_rate,train_seconds,val_seconds,elapsed_seconds,peak_gpu_memory_mb,is_best`；绘制曲线、选择模型、比较耗时 |
| `summary.json` | `schema_version,run_id,status,best_epoch,best_metrics,completed_epochs,elapsed_seconds,total_train_samples_seen,parameter_count,best_checkpoint_sha256,last_checkpoint_sha256,parent_run_id,artifacts`；汇总结果及权重关联 |
| `events.jsonl` | 每条含 `timestamp_utc,event,details`，记录启动、暂停/异常、恢复来源、配置检查、best 更新、完成等事件 |
| `console.log` | 启动参数摘要、模型结构摘要、设备信息、告警、异常堆栈；不得写凭据和整批图片像素 |

Epoch 和 global_step 从 1 开始，global_step 是优化器更新次数；如果引入梯度累积，需额外区分微批次。Accuracy 和所有 P/R/F1 均用 `[0,1]` 数值，报告中再转换百分比；时间用秒，显存用 MiB（字段沿用 `_mb`，实际单位写入环境）；CPU 无显存时记空值，不写 0 假装测得。

训练 loss 和 accuracy 按实际样本数汇总，不能直接平均不等大小 batch。验证每轮遍历完整验证集，固定 43 类计算 macro 指标，零分母记 0，并保存每类 support；val 不 shuffle、不 drop_last。step 指标是日志间隔内的样本加权值，不替代 Epoch 指标；step_seconds 表示整个记录区间耗时，batch_size 仅是最后一批大小，samples_per_second 使用区间总样本数。

每轮结束及时 flush 指标和状态。遇到 NaN/Inf、空数据、标签越界、缺失权重、预处理不匹配等错误必须失败退出，保留已写日志，不能跳过错误后标 completed。

## 权重与运行生命周期

状态为 `prepared → running → completed | failed | interrupted`。准备完成仅表示输入已检查和快照已保存；正式训练启动前还要验证图片、依赖、设备、前向反向和记录器连接。

- 每 Epoch 结束先保存最近完整状态，再落盘该 Epoch 指标。临时文件写完后原子替换，避免半写文件被当作有效 checkpoint。
- best 按验证 Accuracy、Macro-F1 的字典序比较；严格都相同则保留更早 Epoch。不得用测试指标选 best。
- `last.state.pkl` 至少保存模型对应校验、优化器/调度器状态、已完成 Epoch、global_step、当前 best、Python/NumPy 状态、Paddle 可重建种子协议、确定性采样器游标、配置和输入哈希；GPU 完整状态暂未验收。损失缩放器仅在将来正式支持 AMP 后记录。
- CPU 支持批次断点恢复，默认每 50 步保存；验证过程的中断重新执行本轮完整验证。仅加载 `best.pdparams` 不算恢复训练。
- 恢复另建子运行，配置不可静默修改，记录 `parent_run_id`、父状态路径及哈希；使用父运行配置快照和输入副本。科学设置不变，设备或路径变化需记录。子运行日志从父断点的批次后开始，汇总时明确父子链，不把重复 Epoch 拼接两次。
- 每个运行独占目录；同一 GPU 默认只安排一个正式训练任务。并行运行使用不同目录和明确设备，禁止多个进程同时写一个 run。
- 正常完成需达到配置 Epoch 数且 mandatory 日志、summary、best/last 权重完整可加载。手动停止记 interrupted；异常记 failed。管理工具不推进状态；训练器记录 running/completed/failed/interrupted，并在完成前实际重载 best 权重。

`run.json` 的 `started_at_utc` 在真正进入训练后写入，`finished_at_utc` 在终态写入。异常原因写 `error`；遗留 running 状态需核实进程后记录中断事件，不能直接改为 completed。`summary.status` 与 `run.status` 必须一致。

## 代码与数据追溯

用于最终报告的可比较实验应采用已提交的源码与配置。`provenance.json` 记录 commit、工作区状态、源码差异和文件哈希；启动前核验源码及配置未在准备之后变化。

配置、标签、三份清单和数据统计均保存 SHA256 及副本。统计文件还需记录原始数据来源与哈希。环境记录为实测，缺失的训练库记录为 null，不能写成已安装。

## 评估与报告数据

验证选型使用同一完整训练清单与验证清单。结构对比同时控制训练预算与预处理，并保持从头训练。重复种子统计单列均值和标准差，不伪装成新的参数调整。失败、不完整和重复设置不能作为新的有效调参结果；数量目标见 [项目共识](PROJECT.md#验收目标)，不据此预先指定一组超参表。

最终模型选定并冻结后才允许用正式运行的最佳权重执行官方测试。若已经看过测试结果后又调整模型，必须如实披露，不能仍称其为未使用测试集的独立评估。

评估目录至少保存：

- `metrics.json`：split、样本数、Accuracy、Macro-P/R/F1、配置/数据/权重哈希。
- `per_class.csv`：43 类的 ID、名称、Precision、Recall、F1、support。
- `predictions.csv`：sample_id、true_id、pred_id、confidence、43 类概率；能重新计算指标。
- `confusion_matrix.csv` 与对应图：真实类别为行、预测为列，记录标签顺序；原始计数与归一化图明确区分。
- `errors.csv` 与精选错例图：真值、预测、置信度、来源样本和分析备注；不只保存看起来有利的图片。
- 根据 Epoch 日志生成 Loss/Accuracy 曲线；图表注明实验/run_id，两个模型对比表使用相同指标定义。

精简的共享结果写 `experiments/results.csv`，原始记录保留在运行目录。`summarize` 只是读取已有状态和 summary 生成本地索引，不核验真实训练完成，不自动把结果写进团队精选表。报告和共享权重发布前按 `docs/DELIVERY.md` 验收。

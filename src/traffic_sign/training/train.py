"""Paddle 公共训练入口；两个模型共用完整的固定训练集。"""
from __future__ import annotations
import argparse
import csv
import os
import random
import sys
import time
import traceback
from pathlib import Path
from traffic_sign.training.bootstrap import configure_cpu_environment

# 必须在导入 Paddle 前设置；不静默关闭配置要求的确定性。
os.environ["FLAGS_cudnn_deterministic"] = "1"
# 仅命令行训练入口解析线程配置，其他模块导入训练器时不读取命令行。
if __name__ == "__main__" or Path(sys.argv[0]).name == "train.py":
    configure_cpu_environment()
import numpy as np
import paddle
from paddle import nn
from traffic_sign.config import ContractError, json_hash, load_config, read_json
from traffic_sign.data.dataset import build_loaders, replay_seed
from traffic_sign.data.manifests import validate_inputs
from traffic_sign.evaluation.metrics import compute_metrics
from traffic_sign.models import build_model
from traffic_sign.run_management import (capture_environment, file_hash, prepare_run, timestamp,
    write_json, run_lock, source_fingerprints, training_source)
from traffic_sign.training.runtime import event, prepare_resume, update_status
from traffic_sign.training.checkpoints import REPLAY_STRATEGY, atomic_save, load_checkpoint, save_checkpoint

# EPOCH_COLUMNS: 每轮汇总指标 CSV 的固定列顺序，与每轮写入的 history 行一一对应。
EPOCH_COLUMNS = ["epoch", "global_step", "train_samples", "val_samples", "train_loss",
 "train_accuracy", "val_loss", "val_accuracy", "val_macro_precision", "val_macro_recall",
 "val_macro_f1", "learning_rate", "train_seconds", "val_seconds", "elapsed_seconds",
 "peak_gpu_memory_mb", "is_best"]
# STEP_COLUMNS: 训练日志窗口（默认每 log_every 批）写入 metrics_steps.csv 的固定列顺序。
STEP_COLUMNS = ["timestamp_utc", "epoch", "global_step", "batch_size", "loss", "accuracy",
 "learning_rate", "step_seconds", "samples_per_second", "gpu_memory_mb"]


def set_seed(seed, deterministic=True):
    """为 Python、NumPy 和 Paddle 设置同一随机种子。

    参数:
        seed: 训练随机种子，配置为固定整数。
        deterministic: 是否要求确定性训练；当前实现只接受 True。
    返回:
        None。
    异常:
        ContractError: deterministic 为 False 时抛出。
    """
    # 三个库分别保存随机数流，需要同步设置以覆盖数据增强、采样初始化和参数初始化。
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)
    if not deterministic:
        raise ContractError("当前配置要求确定性训练")
    # CPU 发行包不注册 cuDNN flag；GPU 发行包必须落实该设置。
    if paddle.is_compiled_with_cuda():
        paddle.set_flags({"FLAGS_cudnn_deterministic": True})


def resolve_device(name):
    """校验并激活配置指定的计算设备。

    参数:
        name: Paddle 设备名，例如 "cpu" 或 "gpu"。
    返回:
        Paddle set_device 的返回值（当前设备设置结果）。
    异常:
        ContractError: 配置非 CPU，但当前安装的是不支持 CUDA 的 Paddle 时抛出。
    """
    # 非 CPU 设备必须有 CUDA 版 Paddle，禁止悄悄回退到 CPU 后伪装成原实验。
    if name != "cpu" and not paddle.is_compiled_with_cuda():
        raise ContractError(f"配置要求 {name}，但未安装可用 GPU 发行包，请明确选择 cpu")
    return paddle.set_device(name)


def build_optimizer(config, model):
    """根据配置构建与模型参数绑定的优化器。

    参数:
        config: 已解析的完整配置字典，读取 config["training"]["optimizer"]。
        model: 待优化的 Paddle 模型，提供 parameters()。
    返回:
        paddle.optimizer.AdamW 或 Momentum 实例。
    """
    # o: 优化器配置字典，包含 name、learning_rate、weight_decay 及算法特有超参数。
    o = config["training"]["optimizer"]
    # common: 两种优化器共享的构造参数：模型参数、学习率和权重衰减。
    common = dict(parameters=model.parameters(), learning_rate=o["learning_rate"],
                  weight_decay=o["weight_decay"])
    if o["name"] == "adamw":
        # AdamW: 使用配置中的两个 beta 与 epsilon，权重衰减由父类按解耦方式应用。
        return paddle.optimizer.AdamW(beta1=o["betas"][0], beta2=o["betas"][1],
                                       epsilon=o["epsilon"], **common)
    # 其他配置按项目约定走 Momentum 优化器，使用配置的 momentum 系数。
    return paddle.optimizer.Momentum(momentum=o["momentum"], **common)


def checked_loss(criterion, outputs, labels):
    """计算交叉熵损失并检查其是否为有限值。

    参数:
        criterion: 损失函数实例（含可选 label_smoothing）。
        outputs: 模型输出的未归一化 logits，形状 [batch_size, num_classes]。
        labels: 真实类别索引，形状 [batch_size]。
    返回:
        paddle.Tensor: 标量损失。若为 NaN/Inf 则抛出 FloatingPointError。
    """
    # loss: 当前批次的标量平均损失。
    loss = criterion(outputs, labels)
    if not bool(paddle.isfinite(loss).item()):
        raise FloatingPointError("损失为 NaN/Inf，停止训练")
    return loss


def train_epoch(model, loader, criterion, optimizer, *, run_dir, epoch, progress,
                seed, log_every, checkpoint_every, checkpoint):
    """训练一个 epoch，并支持从该 epoch 的中途批次继续。

    参数:
        model: 待训练的 Paddle 模型。
        loader: 训练 DataLoader；其 batch_sampler 支持 set_epoch 精确恢复批次顺序。
        criterion: 损失函数。
        optimizer: 模型优化器。
        run_dir: 当前运行目录，用于追加 metrics_steps.csv。
        epoch: 当前轮次（从 1 开始）。
        progress: 可序列化的训练进度字典，原地累计本 epoch 的加权统计。
        seed: 基础随机种子，与 epoch/step 共同生成每批固定模型种子。
        log_every: 每隔多少个批次写一行步级指标并打印一次。
        checkpoint_every: 每隔多少个批次保存一次完整检查点。
        checkpoint: 无参回调，负责保存当前断点。
    返回:
        tuple[float, float]: 本轮样本加权平均训练损失和训练集准确率。
    """
    # 切换到训练模式，启用 Dropout 等训练期行为（当前模型无 Dropout 也保持语义一致）。
    model.train()
    # sampler: 训练数据批次采样器，保存 total_batches 并可按 epoch 和起始批次恢复。
    sampler = loader.batch_sampler
    # start_batch: 断点已经完成并提交的批次数；0 表示从该轮第一个批次开始。
    start_batch = progress["batch_in_epoch"]
    # 根据 epoch 与 start_batch 重建随机采样顺序，确保恢复后和连续训练完全一致。
    sampler.set_epoch(epoch, start_batch)
    # 从进度字典恢复已累计的损失和、正确样本数、已处理样本数，保证跨批次断点连续。
    total_loss, correct, total = (progress[k] for k in ("epoch_loss_sum", "epoch_correct", "epoch_samples"))
    # previous_seconds: 中断前该轮已经累计的训练耗时，最终会与本进程耗时相加。
    previous_seconds = progress["epoch_train_seconds"]
    if start_batch == sampler.total_batches:
        # 该轮全部批次已提交、只是在验证前中断：直接返回累计指标，不重复训练。
        if total == 0:
            raise ContractError("断点缺少已完成训练轮的统计")
        return total_loss / total, correct / total
    # train_start: 本进程开始处理剩余批次的高精度计时起点。
    train_start = time.perf_counter()
    # window_*: 自上次日志以来窗口内的损失和、正确数与样本数，用于平滑显示中间指标。
    window_loss, window_correct, window_samples = 0.0, 0, 0
    # window_start: 当前日志窗口的计时起点，用于计算吞吐率 samples_per_second。
    window_start = time.perf_counter()
    # step 从已提交批次之后继续编号；images/labels 为本批图像和标签，_ 为未使用的图片路径。
    for step, (images, labels, _) in enumerate(loader, start=start_batch + 1):
        # 不依赖不可序列化的 GeneratorState；恢复和连续运行使用同一批次种子。
        paddle.seed(replay_seed(seed, epoch, step, "model"))
        # outputs: 当前批次的类别 logits。
        outputs = model(images)
        # loss: 当前批次经过有限性检查的损失。
        loss = checked_loss(criterion, outputs, labels)
        # 清空上一批梯度后反向传播，再检查全部参数梯度，最后才执行优化器更新。
        optimizer.clear_grad()
        loss.backward()
        # parameter: 模型中的单个可训练参数；任何非有限梯度都立即中止，避免污染权重。
        for parameter in model.parameters():
            if parameter.grad is not None and not bool(paddle.all(paddle.isfinite(parameter.grad)).item()):
                raise FloatingPointError("梯度为 NaN/Inf，停止训练")
        optimizer.step()
        # count: 当前批次样本数（最后一批可能小于 batch_size）。
        count = int(labels.shape[0])
        # batch_correct: 当前批次预测类别（argmax）与真实标签一致的数量。
        batch_correct = int((outputs.argmax(axis=1) == labels).astype("int64").sum().item())
        # value: 当前批次损失乘样本数，用于按样本数加权累计全轮平均损失。
        value = float(loss.item()) * count
        total_loss += value
        correct += batch_correct
        total += count
        # 每完成一个已提交批次就更新进度字段，下一次 checkpoint() 序列化这里的状态。
        progress["global_step"] += 1
        progress["total_train_samples_seen"] += count
        progress.update(batch_in_epoch=step, epoch_loss_sum=total_loss,
            epoch_correct=correct, epoch_samples=total,
            epoch_train_seconds=previous_seconds + time.perf_counter() - train_start)
        window_loss += value
        window_correct += batch_correct
        window_samples += count
        if step % log_every == 0 or step == sampler.total_batches:
            # seconds: 当前日志窗口实际耗时；吞吐率 = 窗口样本数 / 窗口耗时。
            seconds = time.perf_counter() - window_start
            with (run_dir / "metrics_steps.csv").open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow([timestamp(), epoch, progress["global_step"], count,
                    window_loss/window_samples, window_correct/window_samples, optimizer.get_lr(),
                    seconds, window_samples/seconds, ""])
            # 打印全轮累计指标，同时重置窗口统计以开始下一段平滑统计。
            window_loss, window_correct, window_samples = 0.0, 0, 0
            window_start = time.perf_counter()
            print(f"epoch {epoch} batch {step}/{sampler.total_batches} global_step={progress['global_step']} "
                  f"loss={total_loss/total:.4f} acc={correct/total:.4f}", flush=True)
        # 按配置间隔及轮末保存完整断点，使最新进度始终可恢复。
        if step % checkpoint_every == 0 or step == sampler.total_batches:
            checkpoint()
    if total == 0:
        raise ValueError("训练集为空")
    # 把本轮实际训练耗时写回进度，验证阶段会展示并汇总该值。
    progress["epoch_train_seconds"] = previous_seconds + time.perf_counter() - train_start
    return total_loss / total, correct / total


@paddle.no_grad()
def evaluate_loader(model, loader, criterion, device=None):
    """在无梯度模式下遍历验证集并计算损失与分类指标。

    参数:
        model: 待评估的模型。
        loader: 验证 DataLoader；数据集长度用于按样本数平均损失。
        criterion: 与训练一致的损失函数。
        device: 预留设备参数；当前实现依赖调用前已通过 paddle.set_device 设置设备。
    返回:
        dict: compute_metrics 的结果加上按样本数平均的 "loss"。
    """
    # eval() 关闭训练期行为；装饰器保证整个验证过程不构建反向图。
    model.eval()
    # total_loss: 验证损失的样本加权总和；targets/predictions 收集按批次顺序排列的标签与预测。
    total_loss, targets, predictions = 0.0, [], []
    # images/labels 为一批输入与真实标签；_ 为未使用的路径字段。
    for images, labels, _ in loader:
        # outputs: 验证批次 logits；损失同样经过有限性检查。
        outputs = model(images)
        total_loss += float(checked_loss(criterion, outputs, labels).item()) * int(labels.shape[0])
        # argmax(axis=1) 把 logits 转成预测类别，并转为 NumPy 便于最后统一计算指标。
        predictions.append(outputs.argmax(axis=1).numpy())
        targets.append(labels.numpy())
        if len(targets) % 50 == 0:
            print(f"validation batch {len(targets)}/{len(loader)}", flush=True)
    if not targets:
        raise ValueError("验证集为空")
    # metrics: 包含准确率、macro 精确率/召回率/F1、逐类指标与支持数。
    metrics = compute_metrics(np.concatenate(targets), np.concatenate(predictions))
    # 用数据集总样本数而非批次数平均损失，正确处理最后一批不满的情况。
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


class Tee:
    """把写入内容同时送到终端和运行日志文件的流包装器。"""

    def __init__(self, terminal, log):
        """初始化双写流。

        参数:
            terminal: 原始终端输出流；可因管道断开而被置为 None。
            log: 已打开的 UTF-8 日志文件流。
        """
        # terminal/log 分别保存终端和日志目标，便于 write/flush 同时操作。
        self.terminal, self.log = terminal, log

    def write(self, value):
        """写日志文件并尝试写终端。

        参数:
            value: 待输出的字符串。
        返回:
            int: value 的长度（满足文本流 write 约定）。
        """
        # 先写日志并立即刷新，确保终端异常时训练记录仍完整。
        self.log.write(value)
        self.log.flush()
        if self.terminal is not None:
            try:
                self.terminal.write(value)
            except OSError:
                # 管道被关闭等终端错误不影响训练，后续不再尝试写终端。
                self.terminal = None
        return len(value)

    def flush(self):
        """刷新日志流，并尝试刷新终端；终端异常时停用终端双写。"""
        # 日志文件始终刷新；终端刷新失败同样静默降级，仅记录到文件。
        self.log.flush()
        if self.terminal is not None:
            try:
                self.terminal.flush()
            except OSError:
                self.terminal = None


def write_history(run_dir, history):
    """把全部轮次的汇总指标重写到 metrics_history.csv。

    参数:
        run_dir: 当前运行目录。
        history: 每轮指标字典列表，键与 EPOCH_COLUMNS 对应。
    返回:
        None。采用覆盖写入，保证文件始终是内存历史的完整一致快照。
    """
    # 覆盖写入完整历史，而非追加，避免恢复或重试后出现重复轮次。
    with (run_dir / "metrics_history.csv").open("w", newline="", encoding="utf-8") as stream:
        # DictWriter 按固定列顺序写出每轮字典。
        writer = csv.DictWriter(stream, fieldnames=EPOCH_COLUMNS)
        writer.writeheader()
        writer.writerows(history)


def plot_history(run_dir, history):
    """根据训练历史绘制损失、准确率和验证 Macro-F1 曲线。

    参数:
        run_dir: 当前运行目录，图像输出到其 training_curves.png。
        history: 每轮汇总指标字典列表。
    返回:
        None。
    """
    # 使用无界面 Agg 后端，服务器或命令行环境无需显示器即可保存图片。
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # epochs: 横轴轮次数组；axes 为三个并排子图，分别画损失、准确率和 Macro-F1。
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    # 前两个子图分别绘制 loss 和 accuracy；每个子图含 train/val 两条曲线。
    for axis, metric in zip(axes[:2], ("loss", "accuracy")):
        # split 为 "train" 或 "val"，用于拼接 history 中的对应列名。
        for split in ("train", "val"):
            axis.plot(epochs, [row[f"{split}_{metric}"] for row in history], marker="o", label=split)
        axis.set_title(metric.title())
        axis.legend()
    # 第三个子图展示验证集 Macro-F1，反映各类别均衡后的综合表现。
    axes[2].plot(epochs, [row["val_macro_f1"] for row in history], marker="o", label="val macro F1")
    axes[2].set_title("Validation Macro-F1")
    axes[2].legend()
    # 统一设置横轴标签、网格和整图标题，然后保存并释放画布。
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=.25)
    figure.suptitle(run_dir.name)
    figure.tight_layout()
    figure.savefig(run_dir / "training_curves.png", dpi=130)
    plt.close(figure)


def execute(config, root, run_dir, cpu_threads=None):
    """执行一次完整训练（或从断点续训），并写出全部指标、权重与摘要。

    参数:
        config: 已校验的完整配置字典，决定模型、数据、优化器与日志间隔。
        root: 仓库根目录，用于定位源码指纹和固定数据集快照。
        run_dir: 当前运行目录；输入快照、配置、检查点和输出都写入此处。
        cpu_threads: 可选 CPU 线程数；为 None 时使用配置中的 runtime.cpu_threads。
    返回:
        None。正常返回表示训练轮次已完成并生成 summary.json。
    """
    # cpu_threads 优先用显式覆盖值，其次读取冻结配置；随后同步给 Paddle 原生线程池。
    cpu_threads = cpu_threads or config["runtime"]["cpu_threads"]
    paddle.set_flags({"FLAGS_paddle_num_threads": cpu_threads})
    resolve_device(config["runtime"]["device"])
    set_seed(config["training"]["seed"], config["training"]["deterministic"])
    # env: 先采集 Python/依赖/平台信息，再补充本次训练实际使用的框架、设备与确定性设置。
    env = capture_environment()
    env.update(framework="PaddlePaddle", framework_version=paddle.__version__,
               device=paddle.get_device(), device_verified=True, cuda=paddle.version.cuda(),
               cudnn=paddle.version.cudnn(), cpu_threads=cpu_threads,
               deterministic=config["training"]["deterministic"], replay_strategy=REPLAY_STRATEGY)
    # thread_environment: 记录原生库线程环境变量的实际值，便于复现和排查线程数不一致。
    env["thread_environment"] = {name: os.environ.get(name) for name in
        ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "FLAGS_paddle_num_threads", "OMP_DYNAMIC")}
    write_json(run_dir / "environment.json", env)
    # provenance: 准备阶段冻结的配置、输入与源码哈希，启动前再次核验防止被事后篡改。
    provenance = read_json(run_dir / "provenance.json")
    if json_hash(config) != provenance["config_sha256"]:
        raise ContractError("配置快照哈希不匹配")
    # expected_source/actual_source 分别表示准备时记录的源码与当前磁盘源码指纹。
    expected_source = provenance["source"].get("file_sha256")
    actual_source = source_fingerprints(root)
    if "resume" in provenance and expected_source is not None:
        # 续训仅要求训练相关源码和依赖一致，允许非训练文件（如报告、前端）发生变化。
        expected_source, actual_source = training_source(expected_source), training_source(actual_source)
    if expected_source is not None and actual_source != expected_source:
        raise ContractError("准备后源码或配置发生变化，拒绝启动")
    # 逐个核对输入快照文件的 SHA-256，确保载入的是准备阶段冻结的同一份数据清单。
    # name: 快照文件名；digest: provenance 中记录的期望摘要。
    for name, digest in provenance["input_sha256"].items():
        if file_hash(run_dir / "inputs" / name) != digest:
            raise ContractError(f"输入快照哈希不匹配: {name}")
    print("正在核验训练与验证图片，完成后开始计算。", flush=True)
    # loaders: 包含 train/val 的 DataLoader；splits: 已校验的训练/验证样本记录列表。
    loaders, splits = build_loaders(config, root, manifest_root=run_dir / "inputs")
    # 构建模型并保存结构文本；parameter_count 为全部可训练参数元素总数。
    model = build_model(config)
    (run_dir / "model.txt").write_text(str(model) + "\n", encoding="utf-8")
    parameter_count = sum(int(np.prod(p.shape)) for p in model.parameters())
    # criterion: 带配置标签平滑的交叉熵损失；optimizer 与模型参数绑定。
    criterion = nn.CrossEntropyLoss(label_smoothing=config["training"]["loss"]["label_smoothing"])
    optimizer = build_optimizer(config, model)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    # 预先写好两个 CSV 的表头；name 为输出文件名，columns 为该文件固定列顺序。
    for name, columns in (("metrics_epochs.csv", EPOCH_COLUMNS), ("metrics_steps.csv", STEP_COLUMNS)):
        with (run_dir / name).open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(columns)
    # restored 通过 provenance 是否含 resume 字段区分续训子运行与全新运行。
    restored = "resume" in provenance
    if restored:
        # 通过 NumPy 数组恢复到已有参数/优化器，避免加载阶段额外创建同名 Tensor。
        # progress: 已提交断点中的训练状态；bundle: 同时通过完整性校验的检查点目录。
        progress, bundle = load_checkpoint(run_dir, return_numpy=True)
        # 运行环境（Python/关键包/设备/线程/平台）必须与保存断点时一致。
        if progress["environment_signature"] != environment_signature(env):
            raise ContractError("Python/Paddle/NumPy/Pillow 环境与断点不一致，请使用原训练环境")
        # batches: 每个完整 epoch 的批次数，用于校验 epoch、批次和全局步数之间的换算关系。
        batches = loaders["train"].batch_sampler.total_batches
        if (progress["epoch"] != progress["completed_epochs"] + 1
                or not 0 <= progress["batch_in_epoch"] <= batches
                or progress["global_step"] != progress["completed_epochs"] * batches + progress["batch_in_epoch"]
                or len(progress["history"]) != progress["completed_epochs"]):
            raise ContractError("断点轮次、步数或指标历史不一致")
        # 恢复模型参数、优化器累积量以及 Python/NumPy 随机数状态；Paddle 随机数按批重放。
        model.set_state_dict(paddle.load(str(bundle / "last.pdparams"), return_numpy=True))
        if progress["optimizer"]:
            optimizer.set_state_dict(progress["optimizer"])
        random.setstate(progress["python_rng"])
        # numpy_rng 保存的是随机状态元组；第二项需要还原为 uint32 数组而不是普通列表。
        numpy_rng = list(progress["numpy_rng"])
        numpy_rng[1] = np.asarray(numpy_rng[1], dtype=np.uint32)
        np.random.set_state(tuple(numpy_rng))
        print(f"恢复 epoch={progress['epoch']} batch={progress['batch_in_epoch']} "
              f"global_step={progress['global_step']}，目标共 {config['training']['epochs']} 轮", flush=True)
    else:
        # 全新运行的初始状态；所有键都是可序列化的 Python 基础类型，随检查点一起提交。
        progress = {"epoch": 1, "batch_in_epoch": 0, "completed_epochs": 0, "global_step": 0,
            "epoch_loss_sum": 0., "epoch_correct": 0, "epoch_samples": 0, "epoch_train_seconds": 0.,
            "best_epoch": 0, "best_metrics": {}, "total_train_samples_seen": 0,
            "elapsed_seconds": 0., "history": [], "per_class_history": [],
            # 只有 CPU 且单进程（workers=0）时批次随机序列完全可重放，才允许后续恢复。
            "resume_supported": config["runtime"]["device"] == "cpu" and config["training"]["num_workers"] == 0,
            # paddle_rng 记录每批重新播种的策略名和基础种子，不依赖不可序列化的生成器对象。
            "paddle_rng": {"strategy": REPLAY_STRATEGY, "seed": config["training"]["seed"],
                           "state_serialized": False},
            # 冻结配置/输入哈希以及环境签名，恢复时用于拒绝不一致的断点。
            "config_sha256": provenance["config_sha256"], "input_sha256": provenance["input_sha256"],
            "environment_signature": environment_signature(env)}
    # 总耗时延续父断点，但不计算关机/断连期间的等待时间。
    # previous_elapsed: 之前各次会话已累计的训练秒数；started: 当前会话计时起点。
    previous_elapsed = progress["elapsed_seconds"]
    started = time.perf_counter()

    def checkpoint():
        """把当前轮次、批次、指标、优化器和随机数状态原子保存为完整断点。"""
        # numpy_rng 是 (算法名, uint32 数组, 位置, 标记...) 元组；列表化后便于序列化。
        numpy_rng = list(np.random.get_state())
        # 避免 paddle.load 将 NumPy 的 uint32 随机状态误当成模型 Tensor。
        numpy_rng[1] = numpy_rng[1].tolist()
        # 将累计耗时、Python RNG 与 NumPy RNG 状态一并写入进度字典，再交给检查点模块。
        progress.update(elapsed_seconds=previous_elapsed + time.perf_counter()-started,
                        python_rng=random.getstate(), numpy_rng=tuple(numpy_rng))
        # record: 本次提交写入 latest.json 的指针记录；同时追加事件并打印提交位置。
        record = save_checkpoint(run_dir, model, optimizer, progress)
        event(run_dir, "checkpoint_saved", record)
        print(f"已保存断点: epoch={record['epoch']} batch={record['batch_in_epoch']} "
              f"step={record['global_step']}", flush=True)

    # 打印运行标识、模型结构规模、设备线程数以及数据/轮次规模，便于日志核对。
    print(f"run={run_dir.name} model={config['model']['name']} framework=PaddlePaddle "
          f"device={paddle.get_device()} threads={cpu_threads} params={parameter_count}", flush=True)
    print(f"train={len(splits['train'])} val={len(splits['val'])} epochs={config['training']['epochs']}", flush=True)
    if not restored:
        checkpoint()  # 即使首个训练批次前退出，也可以从初始化状态恢复。
    # 先把初始或恢复得到的历史快照写成 CSV，保证后续任意时刻中断时指标文件可读。
    write_history(run_dir, progress["history"])
    # 从已完成轮次的后一轮继续，直到配置要求的最后一个 epoch。
    for epoch in range(progress["completed_epochs"] + 1, config["training"]["epochs"] + 1):
        # loss/accuracy: 当前 epoch 的训练集样本加权平均损失与准确率。
        loss, accuracy = train_epoch(model, loaders["train"], criterion, optimizer,
            run_dir=run_dir, epoch=epoch, progress=progress, seed=config["training"]["seed"],
            log_every=config["runtime"]["step_log_every"],
            checkpoint_every=config["runtime"]["checkpoint_every_steps"], checkpoint=checkpoint)
        # train_seconds 取自 epoch 内累计值；start 开始计时验证阶段。
        train_seconds = progress["epoch_train_seconds"]
        start = time.perf_counter()
        # val: 验证集损失、准确率、macro 指标与逐类指标。
        val = evaluate_loader(model, loaders["val"], criterion)
        # val_seconds: 本轮完整验证耗时（秒）。
        val_seconds = time.perf_counter() - start
        # 只有 (val_accuracy, val_macro_f1) 字典序严格大于历史最佳才更新最佳权重。
        # prior: 旧的最佳验证指标；首次评估时缺省值 -1 保证一定产生 best。
        prior = progress["best_metrics"]
        is_best = (val["accuracy"], val["macro_f1"]) > (prior.get("val_accuracy", -1.), prior.get("val_macro_f1", -1.))
        if is_best:
            # 记录最佳轮次并把本次四项核心验证指标加上 val_ 前缀保存。
            progress["best_epoch"] = epoch
            progress["best_metrics"] = {"val_"+k: val[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}
            atomic_save(model.state_dict(), run_dir / "checkpoints/best.pdparams")
        # 保留每一轮原始权重，不覆盖早期轮次。
        atomic_save(model.state_dict(), run_dir / f"checkpoints/epoch_{epoch:03d}.pdparams")
        # row 的顺序严格对应 EPOCH_COLUMNS；最新一轮的峰值显存列暂留空。
        row = [epoch, progress["global_step"], len(splits["train"]), len(splits["val"]), loss, accuracy,
               val["loss"], val["accuracy"], val["macro_precision"], val["macro_recall"], val["macro_f1"],
               optimizer.get_lr(), train_seconds, val_seconds, previous_elapsed+time.perf_counter()-started, "", is_best]
        progress["history"].append(dict(zip(EPOCH_COLUMNS, row)))
        # class_metrics: 当前 epoch 各类别的支持数、精确率、召回率与 F1，供逐类分析图使用。
        class_metrics = {"epoch": epoch, "support": val["support"], "precision": val["per_class_precision"],
                         "recall": val["per_class_recall"], "f1": val["per_class_f1"]}
        progress["per_class_history"].append(class_metrics)
        # 进入下一轮前清空当前轮累计量；把 epoch 设为下一轮，使断点状态始终指向尚未完成的位置。
        progress.update(epoch=epoch+1, batch_in_epoch=0, completed_epochs=epoch,
                        epoch_loss_sum=0., epoch_correct=0, epoch_samples=0, epoch_train_seconds=0.)
        checkpoint()  # 将指标历史与完成轮次和优化器作为同一提交保存。
        if is_best:
            # 事件流记录最佳轮次及指标，方便不解析 CSV 也能追踪选优过程。
            event(run_dir, "best_updated", {"epoch": epoch, **progress["best_metrics"]})
        with (run_dir / "metrics_epochs.csv").open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(row)
        # 轮末刷新所有人类可读产物：完整历史、逐类结果和训练曲线图。
        write_history(run_dir, progress["history"])
        write_json(run_dir / "validation_per_class.json", class_metrics)
        write_json(run_dir / "validation_per_class_history.json", progress["per_class_history"])
        plot_history(run_dir, progress["history"])
        print(f"epoch {epoch}/{config['training']['epochs']} train_loss={loss:.4f} train_acc={accuracy:.4f} "
              f"val_loss={val['loss']:.4f} val_acc={val['accuracy']:.4f} val_f1={val['macro_f1']:.4f} "
              f"train_s={train_seconds:.1f} val_s={val_seconds:.1f}", flush=True)
    # 最后一次提交后即使在绘图/summary 阶段中断，恢复也能直接完成收尾。
    write_history(run_dir, progress["history"])
    if progress["per_class_history"]:
        # 收尾阶段重新落盘最近一轮的逐类指标和全部历史，避免上次绘图前中断造成缺失。
        write_json(run_dir / "validation_per_class.json", progress["per_class_history"][-1])
        write_json(run_dir / "validation_per_class_history.json", progress["per_class_history"])
        plot_history(run_dir, progress["history"])
    # 重新载入 best.pdparams 做一次可读性验证，确保最终交付的最佳权重可被 Paddle 读取。
    model.set_state_dict(paddle.load(str(run_dir / "checkpoints/best.pdparams")))
    # run: 当前运行元数据，用于继承 kind（formal 或试跑标记）和父运行 ID。
    run = read_json(run_dir / "run.json")
    # summary.json 汇总最终选优结果、总耗时、训练样本量、参数量及全部产物相对路径。
    write_json(run_dir / "summary.json", {"schema_version": 1, "run_id": run_dir.name,
        "experiment_id": config["experiment"]["id"], "status": "completed", "framework": "PaddlePaddle",
        "kind": run.get("kind", "formal"), "best_epoch": progress["best_epoch"], "best_metrics": progress["best_metrics"],
        "completed_epochs": progress["completed_epochs"], "elapsed_seconds": previous_elapsed+time.perf_counter()-started,
        "session_elapsed_seconds": time.perf_counter()-started,
        "total_train_samples_seen": progress["total_train_samples_seen"], "parameter_count": parameter_count,
        "parent_run_id": run.get("parent_run_id"),
        "best_checkpoint_sha256": file_hash(run_dir / "checkpoints/best.pdparams"),
        "last_checkpoint_sha256": file_hash(run_dir / "checkpoints/last.pdparams"),
        "artifacts": [p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*") if p.is_file()]})


def environment_signature(env):
    """从环境快照中提取会影响训练可复现性的关键字段。

    参数:
        env: capture_environment 生成并在 execute 中补充过的环境字典。
    返回:
        dict: 只含 Python 版本、关键包版本、设备、CPU 线程数和平台的签名，用于断点恢复比对。
    """
    # packages 只保留可能影响数值结果或图像读取的四个包，避免无关环境差异误拒恢复。
    return {"python_version": env["python_version"],
            "packages": {k: env["packages"][k] for k in ("paddlepaddle", "paddlepaddle-gpu", "numpy", "Pillow")},
            "device": env["device"], "cpu_threads": env["cpu_threads"], "platform": env["platform"]}


def main(expected_model=None):
    """训练命令行入口：解析参数、准备或恢复运行目录，并管理运行状态。

    参数:
        expected_model: 可选固定模型名；由 scripts/resnet/train.py 或 scripts/vgg/train.py 传入，
            此时不开放 --model，并拒绝其他模型的配置或父运行。
    返回:
        None。--check-only 校验通过后提前返回；训练异常会更新状态后重新抛出。
    """
    # parser 定义通用参数、互斥的 config/resume 模式以及恢复检查点和只检查开关。
    parser = argparse.ArgumentParser(description="使用完整固定训练集训练交通标志模型")
    parser.add_argument("--root", default=".")
    parser.add_argument("--owner", default="local")
    if expected_model is None:
        parser.add_argument("--model", choices=("resnet18", "vgg11"))
    # mode 保证 --config 与 --resume 不能同时使用，避免配置覆盖与恢复语义冲突。
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--config", help="覆盖本次支持的训练设置的 JSON 文件，不能改变数据集")
    mode.add_argument("--resume", help="从中断运行目录的最近完整检查点恢复")
    parser.add_argument("--resume-point", choices=("latest", "previous"), default="latest",
                        help="仅恢复时使用；最近断点损坏可显式选择上一份")
    parser.add_argument("--check-only", action="store_true", help="只检查配置、固定清单和设备，不创建运行")
    args = parser.parse_args()
    # root: 仓库绝对路径；model: 实际要训练的模型名（固定入口优先于 --model）。
    root = Path(args.root).resolve()
    if not args.owner.strip() or "\n" in args.owner or "\r" in args.owner:
        raise ContractError("负责人不能为空或含换行")
    model = expected_model or args.model
    if args.resume:
        if args.check_only:
            raise ContractError("恢复只读取父运行快照，不同时使用检查模式")
        # 恢复模式从父运行的冻结快照和断点建立独立子运行；previous 表示回退一份断点。
        config, run_dir = prepare_resume(root, args.resume, args.owner, model,
            which="previous" if args.resume_point == "previous" else "current")
    else:
        if args.resume_point != "latest":
            raise ContractError("--resume-point 只用于恢复中断运行")
        # 新运行先读取并合并配置，确保数据清单、模型和 training 参数合法。
        config = load_config(root, model, args.config)
        if args.check_only:
            # 只检查模式不创建任何运行目录：校验固定输入快照与设备可用性后打印摘要并返回。
            inputs = validate_inputs(root, config)
            resolve_device(config["runtime"]["device"])
            # counts: 数据汇总中的 train/val 样本数；与训练 CSV 指纹一起用于快速核对。
            counts = read_json(inputs["dataset_summary.json"])["counts"]
            print(f"检查通过：model={config['model']['name']} train={counts['train']} "
                  f"val={counts['val']} epochs={config['training']['epochs']} "
                  f"train_sha256={file_hash(inputs['train.csv'])} runtime={config['runtime']}", flush=True)
            return
        resolve_device(config["runtime"]["device"])
        # 全新运行：prepare_run 会冻结输入/配置/源码并创建带锁的运行目录。
        run_dir = prepare_run(root, config, args.owner)
    print(f"输出目录: {run_dir}", flush=True)
    # 保存原始终端流；训练期间 stdout/stderr 替换为 Tee，同时写终端与 console.log。
    stdout, stderr = sys.stdout, sys.stderr
    # 对运行目录加独占锁，防止同一目录并发启动两个训练进程。
    with run_lock(run_dir), (run_dir / "console.log").open("w", encoding="utf-8") as log:
        sys.stdout, sys.stderr = Tee(stdout, log), Tee(stderr, log)
        try:
            update_status(run_dir, "running")
            # 固定参数及优化器累积量的内部名称，保证新进程/同进程重建均可恢复。
            with paddle.utils.unique_name.guard():
                execute(config, root, run_dir)
            update_status(run_dir, "completed")
        except BaseException as exc:
            # Ctrl+C 标记为 interrupted，其余异常标记为 failed，并保留错误文本供后续审计。
            update_status(run_dir, "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", str(exc))
            traceback.print_exc()
            raise
        finally:
            # 无论成功失败都恢复真实终端流，避免影响调用者后续输出。
            sys.stdout, sys.stderr = stdout, stderr
    print(f"完成: {run_dir}", flush=True)


if __name__ == "__main__":
    # 作为脚本直接执行时按默认入口解析 --model，并运行完整命令行流程。
    main()

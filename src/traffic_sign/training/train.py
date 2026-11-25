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

EPOCH_COLUMNS = ["epoch", "global_step", "train_samples", "val_samples", "train_loss",
 "train_accuracy", "val_loss", "val_accuracy", "val_macro_precision", "val_macro_recall",
 "val_macro_f1", "learning_rate", "train_seconds", "val_seconds", "elapsed_seconds",
 "peak_gpu_memory_mb", "is_best"]
STEP_COLUMNS = ["timestamp_utc", "epoch", "global_step", "batch_size", "loss", "accuracy",
 "learning_rate", "step_seconds", "samples_per_second", "gpu_memory_mb"]


def set_seed(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)
    if not deterministic:
        raise ContractError("当前配置要求确定性训练")
    # CPU 发行包不注册 cuDNN flag；GPU 发行包必须落实该设置。
    if paddle.is_compiled_with_cuda():
        paddle.set_flags({"FLAGS_cudnn_deterministic": True})


def resolve_device(name):
    if name != "cpu" and not paddle.is_compiled_with_cuda():
        raise ContractError(f"配置要求 {name}，但未安装可用 GPU 发行包，请明确选择 cpu")
    return paddle.set_device(name)


def build_optimizer(config, model):
    o = config["training"]["optimizer"]
    common = dict(parameters=model.parameters(), learning_rate=o["learning_rate"],
                  weight_decay=o["weight_decay"])
    if o["name"] == "adamw":
        return paddle.optimizer.AdamW(beta1=o["betas"][0], beta2=o["betas"][1],
                                       epsilon=o["epsilon"], **common)
    return paddle.optimizer.Momentum(momentum=o["momentum"], **common)


def checked_loss(criterion, outputs, labels):
    loss = criterion(outputs, labels)
    if not bool(paddle.isfinite(loss).item()):
        raise FloatingPointError("损失为 NaN/Inf，停止训练")
    return loss


def train_epoch(model, loader, criterion, optimizer, *, run_dir, epoch, progress,
                seed, log_every, checkpoint_every, checkpoint):
    model.train()
    sampler = loader.batch_sampler
    start_batch = progress["batch_in_epoch"]
    sampler.set_epoch(epoch, start_batch)
    total_loss, correct, total = (progress[k] for k in ("epoch_loss_sum", "epoch_correct", "epoch_samples"))
    previous_seconds = progress["epoch_train_seconds"]
    if start_batch == sampler.total_batches:
        if total == 0:
            raise ContractError("断点缺少已完成训练轮的统计")
        return total_loss / total, correct / total
    train_start = time.perf_counter()
    window_loss, window_correct, window_samples = 0.0, 0, 0
    window_start = time.perf_counter()
    for step, (images, labels, _) in enumerate(loader, start=start_batch + 1):
        # 不依赖不可序列化的 GeneratorState；恢复和连续运行使用同一批次种子。
        paddle.seed(replay_seed(seed, epoch, step, "model"))
        outputs = model(images)
        loss = checked_loss(criterion, outputs, labels)
        optimizer.clear_grad()
        loss.backward()
        for parameter in model.parameters():
            if parameter.grad is not None and not bool(paddle.all(paddle.isfinite(parameter.grad)).item()):
                raise FloatingPointError("梯度为 NaN/Inf，停止训练")
        optimizer.step()
        count = int(labels.shape[0])
        batch_correct = int((outputs.argmax(axis=1) == labels).astype("int64").sum().item())
        value = float(loss.item()) * count
        total_loss += value
        correct += batch_correct
        total += count
        progress["global_step"] += 1
        progress["total_train_samples_seen"] += count
        progress.update(batch_in_epoch=step, epoch_loss_sum=total_loss,
            epoch_correct=correct, epoch_samples=total,
            epoch_train_seconds=previous_seconds + time.perf_counter() - train_start)
        window_loss += value
        window_correct += batch_correct
        window_samples += count
        if step % log_every == 0 or step == sampler.total_batches:
            seconds = time.perf_counter() - window_start
            with (run_dir / "metrics_steps.csv").open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow([timestamp(), epoch, progress["global_step"], count,
                    window_loss/window_samples, window_correct/window_samples, optimizer.get_lr(),
                    seconds, window_samples/seconds, ""])
            window_loss, window_correct, window_samples = 0.0, 0, 0
            window_start = time.perf_counter()
            print(f"epoch {epoch} batch {step}/{sampler.total_batches} global_step={progress['global_step']} "
                  f"loss={total_loss/total:.4f} acc={correct/total:.4f}", flush=True)
        if step % checkpoint_every == 0 or step == sampler.total_batches:
            checkpoint()
    if total == 0:
        raise ValueError("训练集为空")
    progress["epoch_train_seconds"] = previous_seconds + time.perf_counter() - train_start
    return total_loss / total, correct / total


@paddle.no_grad()
def evaluate_loader(model, loader, criterion, device=None):
    model.eval()
    total_loss, targets, predictions = 0.0, [], []
    for images, labels, _ in loader:
        outputs = model(images)
        total_loss += float(checked_loss(criterion, outputs, labels).item()) * int(labels.shape[0])
        predictions.append(outputs.argmax(axis=1).numpy())
        targets.append(labels.numpy())
        if len(targets) % 50 == 0:
            print(f"validation batch {len(targets)}/{len(loader)}", flush=True)
    if not targets:
        raise ValueError("验证集为空")
    metrics = compute_metrics(np.concatenate(targets), np.concatenate(predictions))
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log
    def write(self, value):
        self.log.write(value)
        self.log.flush()
        if self.terminal is not None:
            try:
                self.terminal.write(value)
            except OSError:
                self.terminal = None
        return len(value)
    def flush(self):
        self.log.flush()
        if self.terminal is not None:
            try:
                self.terminal.flush()
            except OSError:
                self.terminal = None


def write_history(run_dir, history):
    with (run_dir / "metrics_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=EPOCH_COLUMNS)
        writer.writeheader()
        writer.writerows(history)


def plot_history(run_dir, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    for axis, metric in zip(axes[:2], ("loss", "accuracy")):
        for split in ("train", "val"):
            axis.plot(epochs, [row[f"{split}_{metric}"] for row in history], marker="o", label=split)
        axis.set_title(metric.title())
        axis.legend()
    axes[2].plot(epochs, [row["val_macro_f1"] for row in history], marker="o", label="val macro F1")
    axes[2].set_title("Validation Macro-F1")
    axes[2].legend()
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=.25)
    figure.suptitle(run_dir.name)
    figure.tight_layout()
    figure.savefig(run_dir / "training_curves.png", dpi=130)
    plt.close(figure)


def execute(config, root, run_dir, cpu_threads=None):
    cpu_threads = cpu_threads or config["runtime"]["cpu_threads"]
    paddle.set_flags({"FLAGS_paddle_num_threads": cpu_threads})
    resolve_device(config["runtime"]["device"])
    set_seed(config["training"]["seed"], config["training"]["deterministic"])
    env = capture_environment()
    env.update(framework="PaddlePaddle", framework_version=paddle.__version__,
               device=paddle.get_device(), device_verified=True, cuda=paddle.version.cuda(),
               cudnn=paddle.version.cudnn(), cpu_threads=cpu_threads,
               deterministic=config["training"]["deterministic"], replay_strategy=REPLAY_STRATEGY)
    env["thread_environment"] = {name: os.environ.get(name) for name in
        ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "FLAGS_paddle_num_threads", "OMP_DYNAMIC")}
    write_json(run_dir / "environment.json", env)
    provenance = read_json(run_dir / "provenance.json")
    if json_hash(config) != provenance["config_sha256"]:
        raise ContractError("配置快照哈希不匹配")
    expected_source = provenance["source"].get("file_sha256")
    actual_source = source_fingerprints(root)
    if "resume" in provenance and expected_source is not None:
        expected_source, actual_source = training_source(expected_source), training_source(actual_source)
    if expected_source is not None and actual_source != expected_source:
        raise ContractError("准备后源码或配置发生变化，拒绝启动")
    for name, digest in provenance["input_sha256"].items():
        if file_hash(run_dir / "inputs" / name) != digest:
            raise ContractError(f"输入快照哈希不匹配: {name}")
    print("正在核验训练与验证图片，完成后开始计算。", flush=True)
    loaders, splits = build_loaders(config, root, manifest_root=run_dir / "inputs")
    model = build_model(config)
    (run_dir / "model.txt").write_text(str(model) + "\n", encoding="utf-8")
    parameter_count = sum(int(np.prod(p.shape)) for p in model.parameters())
    criterion = nn.CrossEntropyLoss(label_smoothing=config["training"]["loss"]["label_smoothing"])
    optimizer = build_optimizer(config, model)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    for name, columns in (("metrics_epochs.csv", EPOCH_COLUMNS), ("metrics_steps.csv", STEP_COLUMNS)):
        with (run_dir / name).open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(columns)
    restored = "resume" in provenance
    if restored:
        # 通过 NumPy 数组恢复到已有参数/优化器，避免加载阶段额外创建同名 Tensor。
        progress, bundle = load_checkpoint(run_dir, return_numpy=True)
        if progress["environment_signature"] != environment_signature(env):
            raise ContractError("Python/Paddle/NumPy/Pillow 环境与断点不一致，请使用原训练环境")
        batches = loaders["train"].batch_sampler.total_batches
        if (progress["epoch"] != progress["completed_epochs"] + 1
                or not 0 <= progress["batch_in_epoch"] <= batches
                or progress["global_step"] != progress["completed_epochs"] * batches + progress["batch_in_epoch"]
                or len(progress["history"]) != progress["completed_epochs"]):
            raise ContractError("断点轮次、步数或指标历史不一致")
        model.set_state_dict(paddle.load(str(bundle / "last.pdparams"), return_numpy=True))
        if progress["optimizer"]:
            optimizer.set_state_dict(progress["optimizer"])
        random.setstate(progress["python_rng"])
        numpy_rng = list(progress["numpy_rng"])
        numpy_rng[1] = np.asarray(numpy_rng[1], dtype=np.uint32)
        np.random.set_state(tuple(numpy_rng))
        print(f"恢复 epoch={progress['epoch']} batch={progress['batch_in_epoch']} "
              f"global_step={progress['global_step']}，目标共 {config['training']['epochs']} 轮", flush=True)
    else:
        progress = {"epoch": 1, "batch_in_epoch": 0, "completed_epochs": 0, "global_step": 0,
            "epoch_loss_sum": 0., "epoch_correct": 0, "epoch_samples": 0, "epoch_train_seconds": 0.,
            "best_epoch": 0, "best_metrics": {}, "total_train_samples_seen": 0,
            "elapsed_seconds": 0., "history": [], "per_class_history": [],
            "resume_supported": config["runtime"]["device"] == "cpu" and config["training"]["num_workers"] == 0,
            "paddle_rng": {"strategy": REPLAY_STRATEGY, "seed": config["training"]["seed"],
                           "state_serialized": False},
            "config_sha256": provenance["config_sha256"], "input_sha256": provenance["input_sha256"],
            "environment_signature": environment_signature(env)}
    # 总耗时延续父断点，但不计算关机/断连期间的等待时间。
    previous_elapsed = progress["elapsed_seconds"]
    started = time.perf_counter()

    def checkpoint():
        numpy_rng = list(np.random.get_state())
        # 避免 paddle.load 将 NumPy 的 uint32 随机状态误当成模型 Tensor。
        numpy_rng[1] = numpy_rng[1].tolist()
        progress.update(elapsed_seconds=previous_elapsed + time.perf_counter()-started,
                        python_rng=random.getstate(), numpy_rng=tuple(numpy_rng))
        record = save_checkpoint(run_dir, model, optimizer, progress)
        event(run_dir, "checkpoint_saved", record)
        print(f"已保存断点: epoch={record['epoch']} batch={record['batch_in_epoch']} "
              f"step={record['global_step']}", flush=True)

    print(f"run={run_dir.name} model={config['model']['name']} framework=PaddlePaddle "
          f"device={paddle.get_device()} threads={cpu_threads} params={parameter_count}", flush=True)
    print(f"train={len(splits['train'])} val={len(splits['val'])} epochs={config['training']['epochs']}", flush=True)
    if not restored:
        checkpoint()  # 即使首个训练批次前退出，也可以从初始化状态恢复。
    write_history(run_dir, progress["history"])
    for epoch in range(progress["completed_epochs"] + 1, config["training"]["epochs"] + 1):
        loss, accuracy = train_epoch(model, loaders["train"], criterion, optimizer,
            run_dir=run_dir, epoch=epoch, progress=progress, seed=config["training"]["seed"],
            log_every=config["runtime"]["step_log_every"],
            checkpoint_every=config["runtime"]["checkpoint_every_steps"], checkpoint=checkpoint)
        train_seconds = progress["epoch_train_seconds"]
        start = time.perf_counter()
        val = evaluate_loader(model, loaders["val"], criterion)
        val_seconds = time.perf_counter() - start
        prior = progress["best_metrics"]
        is_best = (val["accuracy"], val["macro_f1"]) > (prior.get("val_accuracy", -1.), prior.get("val_macro_f1", -1.))
        if is_best:
            progress["best_epoch"] = epoch
            progress["best_metrics"] = {"val_"+k: val[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}
            atomic_save(model.state_dict(), run_dir / "checkpoints/best.pdparams")
        # 保留每一轮原始权重，不覆盖早期轮次。
        atomic_save(model.state_dict(), run_dir / f"checkpoints/epoch_{epoch:03d}.pdparams")
        row = [epoch, progress["global_step"], len(splits["train"]), len(splits["val"]), loss, accuracy,
               val["loss"], val["accuracy"], val["macro_precision"], val["macro_recall"], val["macro_f1"],
               optimizer.get_lr(), train_seconds, val_seconds, previous_elapsed+time.perf_counter()-started, "", is_best]
        progress["history"].append(dict(zip(EPOCH_COLUMNS, row)))
        class_metrics = {"epoch": epoch, "support": val["support"], "precision": val["per_class_precision"],
                         "recall": val["per_class_recall"], "f1": val["per_class_f1"]}
        progress["per_class_history"].append(class_metrics)
        progress.update(epoch=epoch+1, batch_in_epoch=0, completed_epochs=epoch,
                        epoch_loss_sum=0., epoch_correct=0, epoch_samples=0, epoch_train_seconds=0.)
        checkpoint()  # 将指标历史与完成轮次和优化器作为同一提交保存。
        if is_best:
            event(run_dir, "best_updated", {"epoch": epoch, **progress["best_metrics"]})
        with (run_dir / "metrics_epochs.csv").open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(row)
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
        write_json(run_dir / "validation_per_class.json", progress["per_class_history"][-1])
        write_json(run_dir / "validation_per_class_history.json", progress["per_class_history"])
        plot_history(run_dir, progress["history"])
    model.set_state_dict(paddle.load(str(run_dir / "checkpoints/best.pdparams")))
    run = read_json(run_dir / "run.json")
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
    return {"python_version": env["python_version"],
            "packages": {k: env["packages"][k] for k in ("paddlepaddle", "paddlepaddle-gpu", "numpy", "Pillow")},
            "device": env["device"], "cpu_threads": env["cpu_threads"], "platform": env["platform"]}


def main(expected_model=None):
    parser = argparse.ArgumentParser(description="使用完整固定训练集训练交通标志模型")
    parser.add_argument("--root", default=".")
    parser.add_argument("--owner", default="local")
    if expected_model is None:
        parser.add_argument("--model", choices=("resnet18", "vgg11"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--config", help="覆盖本次支持的训练设置的 JSON 文件，不能改变数据集")
    mode.add_argument("--resume", help="从中断运行目录的最近完整检查点恢复")
    parser.add_argument("--resume-point", choices=("latest", "previous"), default="latest",
                        help="仅恢复时使用；最近断点损坏可显式选择上一份")
    parser.add_argument("--check-only", action="store_true", help="只检查配置、固定清单和设备，不创建运行")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not args.owner.strip() or "\n" in args.owner or "\r" in args.owner:
        raise ContractError("负责人不能为空或含换行")
    model = expected_model or args.model
    if args.resume:
        if args.check_only:
            raise ContractError("恢复只读取父运行快照，不同时使用检查模式")
        config, run_dir = prepare_resume(root, args.resume, args.owner, model,
            which="previous" if args.resume_point == "previous" else "current")
    else:
        if args.resume_point != "latest":
            raise ContractError("--resume-point 只用于恢复中断运行")
        config = load_config(root, model, args.config)
        if args.check_only:
            inputs = validate_inputs(root, config)
            resolve_device(config["runtime"]["device"])
            counts = read_json(inputs["dataset_summary.json"])["counts"]
            print(f"检查通过：model={config['model']['name']} train={counts['train']} "
                  f"val={counts['val']} epochs={config['training']['epochs']} "
                  f"train_sha256={file_hash(inputs['train.csv'])} runtime={config['runtime']}", flush=True)
            return
        resolve_device(config["runtime"]["device"])
        run_dir = prepare_run(root, config, args.owner)
    print(f"输出目录: {run_dir}", flush=True)
    stdout, stderr = sys.stdout, sys.stderr
    with run_lock(run_dir), (run_dir / "console.log").open("w", encoding="utf-8") as log:
        sys.stdout, sys.stderr = Tee(stdout, log), Tee(stderr, log)
        try:
            update_status(run_dir, "running")
            # 固定参数及优化器累积量的内部名称，保证新进程/同进程重建均可恢复。
            with paddle.utils.unique_name.guard():
                execute(config, root, run_dir)
            update_status(run_dir, "completed")
        except BaseException as exc:
            update_status(run_dir, "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", str(exc))
            traceback.print_exc()
            raise
        finally:
            sys.stdout, sys.stderr = stdout, stderr
    print(f"完成: {run_dir}", flush=True)


if __name__ == "__main__":
    main()

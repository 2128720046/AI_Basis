"""公共训练循环：配置驱动，记录逐轮指标、权重与运行摘要。

用法（仓库根目录，需 PYTHONPATH=src）：
    python -m traffic_sign.training.train --experiment E01
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torch.nn as nn

from traffic_sign.config import load_config
from traffic_sign.data.dataset import build_loaders
from traffic_sign.evaluation.metrics import compute_metrics
from traffic_sign.models import build_model

EPOCH_COLUMNS = ["epoch", "global_step", "train_samples", "val_samples", "train_loss",
                 "train_accuracy", "val_loss", "val_accuracy", "val_macro_precision",
                 "val_macro_recall", "val_macro_f1", "learning_rate", "train_seconds",
                 "val_seconds", "elapsed_seconds", "peak_gpu_memory_mb", "is_best"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise SystemExit(f"配置要求 {name}，但当前环境没有可用 CUDA；请改配置或换设备")
    return torch.device(name)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total, steps = 0.0, 0, 0, 0
    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
        steps += 1
    return total_loss / total, correct / total, steps


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss, targets, predictions = 0.0, [], []
    for images, labels, _ in loader:
        outputs = model(images.to(device))
        total_loss += criterion(outputs, labels.to(device)).item() * labels.size(0)
        predictions.append(outputs.argmax(1).cpu().numpy())
        targets.append(labels.numpy())
    metrics = compute_metrics(np.concatenate(targets), np.concatenate(predictions))
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


def build_optimizer(config, model):
    settings = config["training"]["optimizer"]
    if settings["name"] == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"],
                                 betas=tuple(settings["betas"]),
                                 eps=settings["epsilon"])
    return torch.optim.SGD(model.parameters(), lr=settings["learning_rate"],
                           weight_decay=settings["weight_decay"],
                           momentum=settings["momentum"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="E01")
    parser.add_argument("--device", default=None, help="显式覆盖 runtime.device")
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    config = load_config(root, args.experiment)
    if args.device:
        config["runtime"]["device"] = args.device
    device = resolve_device(config["runtime"]["device"])

    set_seed(config["training"]["seed"])
    loaders, splits = build_loaders(config, root)

    run_id = (f"{args.experiment}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
              f"_{uuid4().hex[:6]}")
    run_dir = root / config["runtime"]["output_root"] / run_id
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
    (run_dir / "config.resolved.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    model = build_model(config).to(device)
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"run={run_id} model={config['model']['name']} params={parameter_count}")

    criterion = nn.CrossEntropyLoss(label_smoothing=config["training"]["loss"]["label_smoothing"])
    optimizer = build_optimizer(config, model)
    learning_rate = config["training"]["optimizer"]["learning_rate"]

    history_path = run_dir / "metrics_epochs.csv"
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(EPOCH_COLUMNS)

    best = {"epoch": 0, "val_accuracy": -1.0, "val_macro_f1": -1.0}
    started = time.perf_counter()
    global_step = 0
    total_seen = 0

    for epoch in range(1, config["training"]["epochs"] + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc, steps = train_epoch(model, loaders["train"], criterion,
                                                   optimizer, device)
        train_seconds = time.perf_counter() - epoch_start
        global_step += steps
        total_seen += len(splits["train"])

        val_start = time.perf_counter()
        val = evaluate_loader(model, loaders["val"], criterion, device)
        val_seconds = time.perf_counter() - val_start

        is_best = (val["accuracy"], val["macro_f1"]) > (best["val_accuracy"],
                                                       best["val_macro_f1"])
        if is_best:
            best = {"epoch": epoch, "val_accuracy": val["accuracy"],
                    "val_macro_f1": val["macro_f1"]}
            torch.save({"model": config["model"]["name"], "config": config,
                        "state_dict": model.state_dict(), "epoch": epoch},
                       run_dir / "checkpoints/best.pt")
        torch.save({"model": config["model"]["name"], "config": config,
                    "state_dict": model.state_dict(), "epoch": epoch},
                   run_dir / "checkpoints/last.pt")

        row = [epoch, global_step, len(splits["train"]), len(splits["val"]),
               round(train_loss, 6), round(train_acc, 6), round(val["loss"], 6),
               round(val["accuracy"], 6), round(val["macro_precision"], 6),
               round(val["macro_recall"], 6), round(val["macro_f1"], 6),
               learning_rate, round(train_seconds, 2), round(val_seconds, 2),
               round(time.perf_counter() - started, 2), "", is_best]
        with history_path.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(row)
        print(f"epoch {epoch}/{config['training']['epochs']} "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_acc={val['accuracy']:.4f} val_f1={val['macro_f1']:.4f} "
              f"({train_seconds + val_seconds:.0f}s)")

    summary = {
        "schema_version": 1,
        "run_id": run_id,
        "experiment_id": args.experiment,
        "status": "completed",
        "best_epoch": best["epoch"],
        "best_metrics": {"val_accuracy": best["val_accuracy"],
                         "val_macro_f1": best["val_macro_f1"]},
        "completed_epochs": config["training"]["epochs"],
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "total_train_samples_seen": total_seen,
        "parameter_count": parameter_count,
        "best_checkpoint_sha256": file_sha256(run_dir / "checkpoints/best.pt"),
        "last_checkpoint_sha256": file_sha256(run_dir / "checkpoints/last.pt"),
        "parent_run_id": None,
        "artifacts": ["config.resolved.json", "metrics_epochs.csv",
                      "checkpoints/best.pt", "checkpoints/last.pt"],
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"完成，输出目录 {run_dir}")


if __name__ == "__main__":
    main()

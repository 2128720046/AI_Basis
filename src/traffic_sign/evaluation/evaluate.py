"""评估：加载运行目录中的 best.pt，在验证集或官方测试集上计算指标与混淆矩阵。

用法（仓库根目录）：
    python -m traffic_sign.evaluation.evaluate --run outputs/runs/E02_xxx --split test
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from traffic_sign.data.dataset import build_loaders
from traffic_sign.evaluation.metrics import compute_metrics
from traffic_sign.models import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="outputs/runs 下的运行目录")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    run_dir = Path(args.run)
    if not run_dir.is_absolute():
        run_dir = root / run_dir
    config = json.loads((run_dir / "config.resolved.json").read_text(encoding="utf-8"))

    device = torch.device(config["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(run_dir / "checkpoints/best.pt", map_location=device,
                            weights_only=False)
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    loaders, splits = build_loaders(config, root, training=False)
    loader = loaders[args.split]
    criterion = nn.CrossEntropyLoss()

    targets, predictions, probabilities, sample_ids = [], [], [], []
    with torch.no_grad():
        for images, labels, ids in loader:
            outputs = model(images.to(device))
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            probabilities.append(probs)
            predictions.append(probs.argmax(1))
            targets.append(labels.numpy())
            sample_ids.extend(ids)

    targets = np.concatenate(targets)
    predictions = np.concatenate(predictions)
    probabilities = np.concatenate(probabilities)
    metrics = compute_metrics(targets, predictions, config["dataset"]["num_classes"])

    labels = json.loads((root / config["dataset"]["label_map"]).read_text(encoding="utf-8"))
    names = [item["name_zh"] for item in labels]
    out_dir = run_dir / "evaluation" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "per_class.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class_id", "name_zh", "precision", "recall", "f1", "support"])
        for i in range(len(labels)):
            writer.writerow([i, names[i], round(metrics["per_class_precision"][i], 6),
                             round(metrics["per_class_recall"][i], 6),
                             round(metrics["per_class_f1"][i], 6), metrics["support"][i]])

    with (out_dir / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "true_id", "pred_id", "confidence"])
        for sid, true_id, pred_id, probs in zip(sample_ids, targets, predictions, probabilities):
            writer.writerow([sid, int(true_id), int(pred_id), round(float(probs[pred_id]), 6)])

    with (out_dir / "errors.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "true_id", "pred_id", "confidence", "true_name", "pred_name"])
        for sid, true_id, pred_id, probs in zip(sample_ids, targets, predictions, probabilities):
            if true_id != pred_id:
                writer.writerow([sid, int(true_id), int(pred_id),
                                 round(float(probs[pred_id]), 6), names[true_id], names[pred_id]])

    cm = metrics["confusion"]
    np.savetxt(out_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")

    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(cm, cmap="Blues", interpolation="nearest")
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(f"Confusion matrix ({args.split}, n={len(targets)})")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(figure)

    summary = {
        "split": args.split,
        "samples": int(len(targets)),
        "accuracy": round(metrics["accuracy"], 6),
        "macro_precision": round(metrics["macro_precision"], 6),
        "macro_recall": round(metrics["macro_recall"], 6),
        "macro_f1": round(metrics["macro_f1"], 6),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "run_id": config["experiment"]["id"],
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

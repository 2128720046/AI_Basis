"""评估：加载运行目录中的 best.pdparams，在验证集或官方测试集上计算指标与混淆矩阵。

用法（仓库根目录）：
    python -m traffic_sign.evaluation.evaluate --run outputs/runs/resnet18/<run_id> --split val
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
import paddle

from traffic_sign.data.dataset import build_loaders
from traffic_sign.evaluation.metrics import compute_metrics
from traffic_sign.models import build_model
from traffic_sign.run_management import file_hash
from traffic_sign.config import read_json, json_hash, ContractError
from traffic_sign.training.train import resolve_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="完整运行目录")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--root", default=".")
    parser.add_argument("--device", default=None, help="显式指定评估设备，记录在 metrics.json")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    run_dir = Path(args.run)
    if not run_dir.is_absolute():
        run_dir = root / run_dir
    config = json.loads((run_dir / "config.resolved.json").read_text(encoding="utf-8"))

    run = read_json(run_dir / "run.json")
    if run["status"] != "completed":
        raise ContractError("仅评估已完成的运行")
    if args.split == "test" and run.get("kind") in ("feasibility", "stage"):
        raise ContractError("历史测试训练禁止使用官方测试集")
    device = args.device or config["runtime"]["device"]
    resolve_device(device)
    checkpoint_path = run_dir / "checkpoints/best.pdparams"
    if not checkpoint_path.is_file():
        raise ContractError("缺少 Paddle 权重；旧框架权重不能直接加载，需重新训练")
    summary = read_json(run_dir / "summary.json")
    if file_hash(checkpoint_path) != summary["best_checkpoint_sha256"]:
        raise ContractError("权重哈希与训练摘要不一致")
    provenance = read_json(run_dir / "provenance.json")
    if json_hash(config) != provenance["config_sha256"]:
        raise ContractError("配置快照哈希不匹配")
    for name, digest in provenance["input_sha256"].items():
        if file_hash(run_dir / "inputs" / name) != digest:
            raise ContractError(f"输入快照哈希不匹配: {name}")
    model = build_model(config)
    model.set_state_dict(paddle.load(str(checkpoint_path)))
    model.eval()
    loaders, splits = build_loaders(config, root, training=False,
        manifest_root=run_dir / "inputs", requested_splits=(args.split,))
    loader = loaders[args.split]

    targets, predictions, probabilities, sample_ids = [], [], [], []
    with paddle.no_grad():
        for images, labels, ids in loader:
            outputs = model(images)
            probs = paddle.nn.functional.softmax(outputs, axis=1).numpy()
            probabilities.append(probs)
            predictions.append(probs.argmax(1))
            targets.append(labels.numpy())
            sample_ids.extend(ids)

    targets = np.concatenate(targets)
    predictions = np.concatenate(predictions)
    probabilities = np.concatenate(probabilities)
    metrics = compute_metrics(targets, predictions, config["dataset"]["num_classes"])

    labels = json.loads((run_dir / "inputs/label_map.json").read_text(encoding="utf-8"))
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
        writer.writerow(["sample_id", "true_id", "pred_id", "confidence"] + [f"prob_{i}" for i in range(config["dataset"]["num_classes"])])
        for sid, true_id, pred_id, probs in zip(sample_ids, targets, predictions, probabilities):
            writer.writerow([sid, int(true_id), int(pred_id), round(float(probs[pred_id]), 6), *[float(v) for v in probs]])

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
        "checkpoint_epoch": summary["best_epoch"],
        "run_id": run_dir.name,
        "framework": "PaddlePaddle",
        "device": device,
        "config_sha256": provenance["config_sha256"],
        "input_sha256": provenance["input_sha256"],
        "checkpoint_sha256": file_hash(checkpoint_path),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

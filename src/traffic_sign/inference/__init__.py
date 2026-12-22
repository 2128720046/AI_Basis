"""共享单图预测：按已完成运行的快照重建模型、确定性预处理和标签映射。

命令行（仓库根目录）：
    python -m traffic_sign.inference --run outputs/runs/vgg11/<run_id> --image <图片路径>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import paddle
from PIL import Image

from traffic_sign.config import ContractError, json_hash, read_json
from traffic_sign.data.dataset import build_transforms
from traffic_sign.models import build_model
from traffic_sign.run_management import file_hash


@dataclass(frozen=True)
class RunArtifacts:
    """一次已完成运行的只读元数据；加载模型前先完成哈希与结构校验。"""

    # 运行目录和标识用于定位产物；模型/指标用于展示和调用方记录。
    run_dir: Path
    run_id: str
    model_name: str
    best_epoch: int
    val_accuracy: float | None
    val_macro_f1: float | None
    config: dict
    # class_names 的顺序必须与训练时的 0–42 标签顺序一致。
    class_names: tuple[str, ...]
    checkpoint: Path


class RunCheckpoint:
    """已加载的运行快照；同一实例可重复预测，不做训练轮次无关的状态修改。"""

    def __init__(self, artifacts: RunArtifacts, model, transform):
        """绑定只读元数据、已加载模型和确定性预处理对象。"""
        self.artifacts = artifacts
        self.model = model
        self.transform = transform


def _metric(summary: dict, key: str) -> float | None:
    """读取 summary.best_metrics 中的指标；缺失返回 None，非法数值抛出合同错误。"""
    metrics = summary.get("best_metrics", {})
    if not isinstance(metrics, dict):
        raise ContractError("运行摘要中的验证指标无效")
    value = metrics.get(key)
    if value is None:
        return None
    # bool 是 int 子类，必须排除；只接受有限的数值指标。
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ContractError("运行摘要中的验证指标无效")
    return float(value)


def inspect_run(run_dir) -> RunArtifacts:
    """校验运行目录可安全用于推理；不加载 Paddle 模型。"""
    # 先确认目录、完成状态和 run_id 一致，避免加载半成品或被中断的运行。
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise ContractError(f"运行目录不存在: {run_dir}")
    run = read_json(run_dir / "run.json")
    if not isinstance(run, dict) or run.get("status") != "completed":
        raise ContractError("仅支持已完成且未被中断的运行")
    if run.get("run_id") != run_dir.name:
        raise ContractError("运行标识与目录名不一致")
    config = read_json(run_dir / "config.resolved.json")
    provenance = read_json(run_dir / "provenance.json")
    summary = read_json(run_dir / "summary.json")
    if not all(isinstance(item, dict) for item in (config, provenance, summary)):
        raise ContractError("运行元数据格式无效")
    # 配置快照哈希必须和 provenance 一致，模型名和类别数必须属于当前支持范围。
    if json_hash(config) != provenance.get("config_sha256"):
        raise ContractError("配置快照哈希不匹配")
    dataset = config.get("dataset") if isinstance(config.get("dataset"), dict) else {}
    model_config = config.get("model") if isinstance(config.get("model"), dict) else {}
    model_name = model_config.get("name")
    if model_name not in ("resnet18", "vgg11"):
        raise ContractError("运行快照中的模型类型不受支持")
    num_classes = dataset.get("num_classes")
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes <= 0:
        raise ContractError("运行快照中的类别数无效")
    checkpoint = run_dir / "checkpoints/best.pdparams"
    if not checkpoint.is_file():
        raise ContractError("缺少 best 权重")
    # 权重文件哈希必须等于训练摘录入库的值，防止权重被替换或截断。
    if file_hash(checkpoint) != summary.get("best_checkpoint_sha256"):
        raise ContractError("best 权重哈希与训练摘要不一致")
    label_path = run_dir / "inputs/label_map.json"
    if not label_path.is_file():
        raise ContractError("缺少标签快照")
    expected_label_hash = provenance.get("input_sha256")
    if not isinstance(expected_label_hash, dict):
        raise ContractError("运行快照缺少输入哈希")
    if file_hash(label_path) != expected_label_hash.get("label_map.json"):
        raise ContractError("标签快照哈希不匹配")
    labels = read_json(label_path)
    # 标签数量必须等于模型输出类别数，且 class_id 按 0..N-1 顺序排列。
    if not isinstance(labels, list) or len(labels) != num_classes:
        raise ContractError("标签数量与类别数不一致")
    class_names = []
    for class_id, item in enumerate(labels):
        if (not isinstance(item, dict) or item.get("class_id") != class_id
                or not isinstance(item.get("name_zh"), str) or not item["name_zh"].strip()):
            raise ContractError("标签快照格式无效")
        class_names.append(item["name_zh"])
    best_epoch = summary.get("best_epoch")
    if isinstance(best_epoch, bool) or not isinstance(best_epoch, int) or best_epoch < 1:
        raise ContractError("运行摘要缺少有效的最佳轮次")
    return RunArtifacts(run_dir=run_dir, run_id=run.get("run_id"), model_name=model_name,
                        best_epoch=best_epoch, val_accuracy=_metric(summary, "val_accuracy"),
                        val_macro_f1=_metric(summary, "val_macro_f1"), config=config,
                        class_names=tuple(class_names), checkpoint=checkpoint)


def load_run(run_dir, *, device: str = "cpu") -> RunCheckpoint:
    """加载并复用一次运行；默认使用 CPU，保证本地离线演示不依赖训练设备。"""
    # 读取元数据并做全部完整性校验，确认通过后才开始构建模型。
    artifacts = inspect_run(run_dir)
    if device != "cpu" and not paddle.is_compiled_with_cuda():
        raise ContractError(f"推理需要 {device}，但当前 Paddle 未提供 GPU 支持")
    paddle.set_device(device)
    model = build_model(artifacts.config)
    model.set_state_dict(paddle.load(str(artifacts.checkpoint)))
    # 推理关闭 Dropout 并固定 BN 行为；预处理使用 training=False 的确定性版本。
    model.eval()
    return RunCheckpoint(artifacts, model, build_transforms(artifacts.config, training=False))


def predict_image(image: Image.Image, checkpoint: RunCheckpoint) -> dict:
    """单图预测；输出与训练、评估共用的确定性预处理和标签顺序。"""
    # 只接受已经解码的 PIL 图片，真正的模型输入统一由 checkpoint.transform 生成。
    if not isinstance(image, Image.Image):
        raise ContractError("预测输入必须是 PIL 图像")
    pixels = checkpoint.transform(image)
    # 单张图是 CHW，增加 batch 维变成 [1,3,H,W] 后送入模型。
    tensor = paddle.to_tensor(pixels[None, ...])
    with paddle.no_grad():
        logits = checkpoint.model(tensor)
    # 校验输出形状为 [1,43]，再对 logits 做 softmax 取最大概率类别。
    expected = [1, len(checkpoint.artifacts.class_names)]
    if list(logits.shape) != expected:
        raise ContractError(f"模型输出维度异常: {list(logits.shape)}")
    probabilities = paddle.nn.functional.softmax(logits, axis=1).numpy()[0]
    class_id = int(probabilities.argmax())
    confidence = float(probabilities[class_id])
    # 置信度应位于 [0,1]，异常值按合同错误处理，不把坏结果返回给前端。
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ContractError("模型输出的置信度无效")
    return {"class_id": class_id,
            "class_name": checkpoint.artifacts.class_names[class_id],
            "confidence": confidence}


def main(argv=None) -> int:
    """命令行单图推理入口，返回 0 表示成功，返回 2 表示输入或运行校验失败。"""
    parser = argparse.ArgumentParser(description="已完成运行的本地单图预测")
    parser.add_argument("--run", required=True, help="已完成运行目录")
    parser.add_argument("--image", required=True, help="单张 PNG/JPEG 图片")
    parser.add_argument("--device", default="cpu", help="推理设备，默认 cpu")
    args = parser.parse_args(argv)
    try:
        checkpoint = load_run(args.run, device=args.device)
        # image.load() 会完整解码图片，避免损坏文件在预测阶段才报错。
        with Image.open(args.image) as image:
            image.load()
            result = predict_image(image, checkpoint)
    except (ContractError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    print(json.dumps({"run_id": checkpoint.artifacts.run_id,
                      "model_name": checkpoint.artifacts.model_name,
                      **result}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

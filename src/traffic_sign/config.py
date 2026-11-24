"""Strict, dependency-free experiment configuration handling."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath


class ContractError(ValueError):
    """A project configuration or data contract was violated."""


SCHEMA = {
    "schema_version": int,
    "experiment": {"id": str, "name": str, "kind": str, "changed_factors": []},
    "dataset": {"name": str, "num_classes": int, "root": str, "label_map": str,
                "summary": str, "train_manifest": str, "val_manifest": str,
                "test_manifest": str, "split_seed": int, "validation_fraction": float,
                "group_by": str},
    "preprocess": {"color_mode": str, "input_size": [int, int], "resize_mode": str,
                   "interpolation": str, "padding_value": [int, int, int], "scale": float,
                   "mean": [float, float, float], "std": [float, float, float],
                   "augmentation": {"enabled": bool, "brightness": float, "contrast": float,
                                    "rotation_degrees": float, "blur_probability": float,
                                    "blur_radius": float, "horizontal_flip": bool}},
    "model": {"name": str, "pretrained": bool, "resnet_stem_pool_stride": int,
              "vgg_head": {"pool_size": [int, int], "hidden_dims": [int], "dropout": float}},
    "training": {"seed": int, "epochs": int, "batch_size": int,
                 "optimizer": {"name": str, "learning_rate": float, "weight_decay": float,
                               "betas": [float, float], "epsilon": float, "momentum": float},
                 "scheduler": str, "loss": {"name": str, "label_smoothing": float,
                                            "class_weights": None},
                 "precision": str, "gradient_accumulation_steps": int,
                 "gradient_clip_norm": None, "num_workers": int, "deterministic": bool,
                 "shuffle_train": bool, "drop_last": bool, "early_stopping": bool},
    "selection": {"primary": str, "secondary": str, "direction": str, "tie_breaker": str},
    "runtime": {"device": str, "output_root": str, "checkpoint_every_epochs": int,
                "step_log_every": int, "cpu_threads": int, "checkpoint_every_steps": int},
}


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: _invalid(x))
    except (OSError, ValueError) as exc:
        raise ContractError(f"无法读取有效 JSON: {path}: {exc}") from exc


def _invalid(value):
    raise ValueError(f"非有限 JSON 数值: {value}")


def json_hash(value) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def merge(base: dict, patch: dict, prefix="") -> dict:
    if not isinstance(base, dict) or not isinstance(patch, dict):
        raise ContractError(f"{prefix or '配置'} 必须是对象")
    result = copy.deepcopy(base)
    for key, value in patch.items():
        name = f"{prefix}.{key}" if prefix else key
        if key not in base:
            raise ContractError(f"未知配置项: {name}")
        if isinstance(base[key], dict):
            result[key] = merge(base[key], value, name)
        else:
            result[key] = copy.deepcopy(value)
    return result


def relative_path(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ContractError(f"要求仓库内的 POSIX 相对路径: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path == PurePosixPath("."):
        raise ContractError(f"路径越界或为空: {value}")
    target = (root / Path(*path.parts)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ContractError(f"路径越界: {value}")
    return target


def _require(condition, message):
    if not condition:
        raise ContractError(message)


def _shape(value, template, name="config"):
    if isinstance(template, type):
        if template is float:
            _require(type(value) in (int, float) and math.isfinite(value), f"{name} 必须是有限数值")
        else:
            _require(type(value) is template, f"{name} 类型错误")
    elif isinstance(template, dict):
        _require(isinstance(value, dict), f"{name} 必须是对象")
        _require(set(value) == set(template), f"{name} 的字段不完整或含未知项")
        for key in template:
            _shape(value[key], template[key], f"{name}.{key}")
    elif isinstance(template, list):
        _require(isinstance(value, list), f"{name} 必须是列表")
        if template:
            _require(len(value) == len(template), f"{name} 长度错误")
            for item, example in zip(value, template):
                _shape(item, example, name)
        else:
            _require(all(isinstance(x, str) for x in value), f"{name} 必须是字符串列表")
    elif template is None:
        _require(value is None, f"{name} 暂不支持非 null 设置")


def validate_config(config: dict, template: dict, root: Path):
    # Keep legacy snapshots byte/hash compatible; only the validation view gets a default.
    model = config.get("model") if isinstance(config, dict) else None
    if isinstance(model, dict) and "resnet_stem_pool_stride" not in model:
        config = {**config, "model": {**model, "resnet_stem_pool_stride": 2}}
    _shape(config, template)
    d, p, m, t = (config[k] for k in ("dataset", "preprocess", "model", "training"))
    e, s, r = (config[k] for k in ("experiment", "selection", "runtime"))
    _require(config["schema_version"] == 1, "不支持的配置版本")
    _require(bool(re.fullmatch(r"(?:E\d{2,}|RESNET18|VGG11)", e["id"])), "无效的运行配置标识")
    _require(bool(e["name"].strip()), "实验名称不能为空")
    _require(e["kind"] in ("baseline", "tuning", "supplement"), "未知实验类型")
    _require(len(set(e["changed_factors"])) == len(e["changed_factors"]), "变化项不能重复")
    _require(d["name"] == "GTSRB" and d["num_classes"] == 43, "当前任务固定为 GTSRB 43 类")
    _require(d["group_by"] == "track_id", "必须按 track 分组")
    _require(d["split_seed"] >= 0 and 0 < d["validation_fraction"] < 1, "划分参数无效")
    for key in ("root", "label_map", "summary", "train_manifest", "val_manifest", "test_manifest"):
        relative_path(root, d[key])
    output = relative_path(root, r["output_root"])
    _require(output.is_relative_to((root / "outputs").resolve()) and output != (root / "outputs").resolve(),
             "运行目录必须位于 outputs 的子目录")
    _require(p["color_mode"] == "RGB" and p["resize_mode"] == "letterbox"
             and p["interpolation"] == "bilinear", "当前仅支持 RGB + letterbox + bilinear")
    _require(all(32 <= v <= 512 for v in p["input_size"]), "输入尺寸必须在 32–512 内")
    _require(all(0 <= v <= 255 for v in p["padding_value"]), "填充值越界")
    _require(p["scale"] > 0 and all(v > 0 for v in p["std"]), "scale/std 必须为正")
    _require(all(0 <= v <= 1 for v in p["mean"]), "mean 必须在 [0,1]")
    a = p["augmentation"]
    _require(not a["horizontal_flip"], "交通标志禁止默认水平翻转")
    _require(0 <= a["brightness"] <= 1 and 0 <= a["contrast"] <= 1
             and 0 <= a["rotation_degrees"] <= 15 and 0 <= a["blur_probability"] <= 1
             and a["blur_radius"] >= 0, "增强参数越界")
    _require(m["name"] in ("vgg11", "resnet18"), "当前只支持两种计划模型")
    _require(m["vgg_head"]["pool_size"] == [1, 1]
             and m["vgg_head"]["hidden_dims"] == [256]
             and m["vgg_head"]["dropout"] == 0.5, "当前轻量分类头固定，结构变更需扩展合同")
    _require(m["resnet_stem_pool_stride"] in (1, 2), "ResNet18 首个 MaxPool 步幅必须为 1 或 2")
    _require(m["name"] == "resnet18" or m["resnet_stem_pool_stride"] == 2,
             "ResNet18 首个 MaxPool 步幅不适用于 VGG11")
    _require(not m["pretrained"], "当前仅支持从头训练，不自动下载预训练权重")
    for key in ("epochs", "batch_size", "gradient_accumulation_steps"):
        _require(t[key] > 0, f"training.{key} 必须为正整数")
    _require(t["seed"] >= 0 and t["num_workers"] >= 0, "种子/workers 不得为负")
    _require(t["precision"] == "fp32" and t["scheduler"] == "constant"
             and t["gradient_accumulation_steps"] == 1 and not t["early_stopping"],
             "骨架当前只定义 FP32、恒定学习率、无梯度累积和无早停")
    _require(t["deterministic"] and t["shuffle_train"] and not t["drop_last"],
             "当前要求确定性开关、训练 shuffle、不丢弃最后一批")
    _require(t["loss"]["name"] == "cross_entropy" and 0 <= t["loss"]["label_smoothing"] < 1,
             "损失设置无效")
    o = t["optimizer"]
    _require(o["name"] in ("adamw", "sgd") and o["learning_rate"] > 0
             and o["weight_decay"] >= 0 and o["epsilon"] > 0
             and all(0 <= b < 1 for b in o["betas"]) and 0 <= o["momentum"] < 1,
             "优化器参数无效")
    _require(s == {"primary": "val_accuracy", "secondary": "val_macro_f1",
                   "direction": "max", "tie_breaker": "earliest_epoch"}, "模型选择规则必须统一")
    _require(bool(re.fullmatch(r"cpu|gpu:\d+", r["device"])), "device 必须是 cpu 或 gpu:N")
    _require(r["checkpoint_every_epochs"] == 1 and r["step_log_every"] > 0, "保存/日志间隔无效")
    _require(r["cpu_threads"] > 0 and r["checkpoint_every_steps"] > 0, "线程/断点间隔必须为正整数")


def load_config(root: Path, model: str | None = None, override: str | Path | None = None) -> dict:
    config = read_json(root / "configs/base.json")
    _shape(config, SCHEMA)
    if model is not None:
        _require(model in ("resnet18", "vgg11"), "未知模型")
        config["model"]["name"] = model
        config["experiment"].update(id=model.upper(), name=model)
    if override is not None:
        patch = read_json(root / override)
        _require(isinstance(patch, dict) and not set(patch) - {"training", "preprocess", "runtime", "model"},
                 "覆盖配置仅允许受支持的 training、preprocess、runtime、model 设置；两个模型必须共用固定数据清单")
        if "model" in patch:
            _require(config["model"]["name"] == "resnet18" and isinstance(patch["model"], dict)
                     and set(patch["model"]) == {"resnet_stem_pool_stride"},
                     "仅 ResNet18 允许覆盖 model.resnet_stem_pool_stride")
        _require(not isinstance(patch.get("runtime"), dict) or "output_root" not in patch["runtime"],
                 "覆盖配置不可更改产物目录")
        config = merge(config, patch)
    validate_config(config, SCHEMA, root)
    return config

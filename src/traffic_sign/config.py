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
    "model": {"name": str, "pretrained": bool,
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
                "step_log_every": int},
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
    _shape(config, template)
    d, p, m, t = (config[k] for k in ("dataset", "preprocess", "model", "training"))
    e, s, r = (config[k] for k in ("experiment", "selection", "runtime"))
    _require(config["schema_version"] == 1, "不支持的配置版本")
    _require(bool(re.fullmatch(r"E\d{2,}", e["id"])), "实验 ID 必须为 E 加至少两位数字")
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
    _require(not m["pretrained"] or e["kind"] == "supplement", "预训练必须单列 supplement 实验")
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


def load_config(root: Path, experiment_id: str) -> dict:
    _require(bool(re.fullmatch(r"E\d{2,}", experiment_id)), "无效实验 ID")
    base = read_json(root / "configs/base.json")
    _shape(base, SCHEMA)
    patch = read_json(root / f"configs/experiments/{experiment_id}.json")
    config = merge(base, patch)
    validate_config(config, SCHEMA, root)
    _require(config["experiment"]["id"] == experiment_id, "实验 ID 与文件名不一致")
    return config


def differences(left: dict, right: dict, prefix="") -> list[str]:
    changed = []
    for key in left:
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(left[key], dict):
            changed.extend(differences(left[key], right[key], path))
        elif left[key] != right[key]:
            changed.append(path)
    return sorted(changed)


def validate_matrix(root: Path) -> dict[str, dict]:
    configs = {path.stem: load_config(root, path.stem)
               for path in sorted((root / "configs/experiments").glob("E*.json"))}
    _require({f"E{i:02d}" for i in range(1, 13)} <= configs.keys(), "缺少 E01–E12 配置")
    one, two = copy.deepcopy(configs["E01"]), copy.deepcopy(configs["E02"])
    one.pop("experiment"); two.pop("experiment")
    _require(configs["E01"]["model"]["name"] == "vgg11"
             and configs["E02"]["model"]["name"] == "resnet18", "基线模型映射错误")
    _require(differences(one, two) == ["model.name"], "两个基线只能在模型名称上不同")
    seen = set()
    for key, config in configs.items():
        info = config["experiment"]
        scientific = copy.deepcopy(config)
        scientific.pop("experiment"); scientific.pop("runtime")
        signature = json_hash(scientific)
        _require(signature not in seen, f"{key} 与已有实验科学设置重复")
        seen.add(signature)
        if key in ("E01", "E02"):
            _require(info["kind"] == "baseline" and not info["changed_factors"], "基线声明错误")
        elif info["kind"] == "tuning":
            reference = copy.deepcopy(configs["E01" if config["model"]["name"] == "vgg11" else "E02"])
            actual = copy.deepcopy(config)
            reference.pop("experiment"); actual.pop("experiment")
            reference.pop("runtime"); actual.pop("runtime")
            delta = differences(reference, actual)
            _require(bool(delta) and delta == sorted(info["changed_factors"]),
                     f"{key} 实际变化 {delta} 与 changed_factors 不一致")
    _require(all(configs[f"E{i:02d}"]["experiment"]["kind"] == "tuning" for i in range(3, 13)),
             "E03–E12 必须为有效调参配置")
    return configs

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


# 配置结构模板：字典键必须与本模板完全一致，列表模板描述固定长度和元素类型。
# 训练入口、数据校验和运行准备都依赖它阻止未知字段或错误类型进入实验。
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
    """读取严格 JSON；文件不可读、格式错误或含 NaN/Infinity 时统一转为合同错误。"""
    try:
        # parse_constant 会在遇到 NaN、Infinity 等非标准数值时被调用并拒绝。
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: _invalid(x))
    except (OSError, ValueError) as exc:
        raise ContractError(f"无法读取有效 JSON: {path}: {exc}") from exc


def _invalid(value):
    """拒绝 JSON 中不允许出现的非有限数值常量。"""
    raise ValueError(f"非有限 JSON 数值: {value}")


def json_hash(value) -> str:
    """对规范化 JSON 文本计算 SHA256，用于配置、输入和运行快照校验。"""
    # 固定键顺序、紧凑分隔符并禁止 NaN，保证同一对象得到稳定哈希。
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def merge(base: dict, patch: dict, prefix="") -> dict:
    """把覆盖配置递归合并到基础配置；未知键直接拒绝，避免悄悄忽略拼写错误。"""
    if not isinstance(base, dict) or not isinstance(patch, dict):
        raise ContractError(f"{prefix or '配置'} 必须是对象")
    # 深拷贝基础配置，确保调用者持有的 base 对象不会被修改。
    result = copy.deepcopy(base)
    for key, value in patch.items():
        name = f"{prefix}.{key}" if prefix else key
        if key not in base:
            raise ContractError(f"未知配置项: {name}")
        if isinstance(base[key], dict):
            # 嵌套字典递归合并，子字段仍遵守同样的未知键检查。
            result[key] = merge(base[key], value, name)
        else:
            # 列表和标量整体覆盖，例如 betas 或 input_size 必须一次给完整值。
            result[key] = copy.deepcopy(value)
    return result


def relative_path(root: Path, value: str) -> Path:
    """把配置中的 POSIX 相对路径解析到仓库内部，拒绝绝对路径、盘符和路径逃逸。"""
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ContractError(f"要求仓库内的 POSIX 相对路径: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path == PurePosixPath("."):
        raise ContractError(f"路径越界或为空: {value}")
    # 解析后再次确认目标仍位于根目录下，防止符号链接或组合路径绕过字符串检查。
    target = (root / Path(*path.parts)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ContractError(f"路径越界: {value}")
    return target


def _require(condition, message):
    """配置合同断言：条件不满足时抛出统一异常。"""
    if not condition:
        raise ContractError(message)


def _shape(value, template, name="config"):
    """按 SCHEMA 模板递归检查类型；布尔值不会被当成整数，浮点必须是有限值。"""
    if isinstance(template, type):
        if template is float:
            # JSON 中 int 也可作为浮点配置；bool 是 int 子类，必须单独排除。
            _require(type(value) in (int, float) and math.isfinite(value), f"{name} 必须是有限数值")
        else:
            # 使用 type(...) is 而不是 isinstance，确保 bool 不能冒充 int。
            _require(type(value) is template, f"{name} 类型错误")
    elif isinstance(template, dict):
        # 字典字段必须完整且不能多出模板之外的键。
        _require(isinstance(value, dict), f"{name} 必须是对象")
        _require(set(value) == set(template), f"{name} 的字段不完整或含未知项")
        for key in template:
            _shape(value[key], template[key], f"{name}.{key}")
    elif isinstance(template, list):
        _require(isinstance(value, list), f"{name} 必须是列表")
        if template:
            # 非空模板表示固定长度、逐位置校验类型。
            _require(len(value) == len(template), f"{name} 长度错误")
            for item, example in zip(value, template):
                _shape(item, example, name)
        else:
            # 空模板用于 changed_factors 这类字符串列表。
            _require(all(isinstance(x, str) for x in value), f"{name} 必须是字符串列表")
    elif template is None:
        # 当前明确只接受 null，防止未来开关被随意写入非空值。
        _require(value is None, f"{name} 暂不支持非 null 设置")


def validate_config(config: dict, template: dict, root: Path):
    """执行结构校验和全部业务约束，是配置进入运行快照前的最后一道检查。"""
    # Keep legacy snapshots byte/hash compatible; only the validation view gets a default.
    # 旧快照可能没有首个 MaxPool 步幅字段；只在本次校验视图中补默认值 2，
    # 不改写原始快照，因此旧运行的配置哈希仍保持兼容。
    model = config.get("model") if isinstance(config, dict) else None
    if isinstance(model, dict) and "resnet_stem_pool_stride" not in model:
        config = {**config, "model": {**model, "resnet_stem_pool_stride": 2}}
    _shape(config, template)
    # 按配置区域拆出变量，下面逐块检查业务约束。
    d, p, m, t = (config[k] for k in ("dataset", "preprocess", "model", "training"))
    e, s, r = (config[k] for k in ("experiment", "selection", "runtime"))
    # 实验标识和实验元信息：标识用于目录命名，变化因素不能重复。
    _require(config["schema_version"] == 1, "不支持的配置版本")
    _require(bool(re.fullmatch(r"(?:E\d{2,}|RESNET18|VGG11)", e["id"])), "无效的运行配置标识")
    _require(bool(e["name"].strip()), "实验名称不能为空")
    _require(e["kind"] in ("baseline", "tuning", "supplement"), "未知实验类型")
    _require(len(set(e["changed_factors"])) == len(e["changed_factors"]), "变化项不能重复")
    # 数据合同固定为 GTSRB 43 类、按 track 分组，并要求清单路径都在仓库内。
    _require(d["name"] == "GTSRB" and d["num_classes"] == 43, "当前任务固定为 GTSRB 43 类")
    _require(d["group_by"] == "track_id", "必须按 track 分组")
    _require(d["split_seed"] >= 0 and 0 < d["validation_fraction"] < 1, "划分参数无效")
    for key in ("root", "label_map", "summary", "train_manifest", "val_manifest", "test_manifest"):
        relative_path(root, d[key])
    # 运行目录只能是 outputs 下的独立子目录，避免产物散落或覆盖仓库文件。
    output = relative_path(root, r["output_root"])
    _require(output.is_relative_to((root / "outputs").resolve()) and output != (root / "outputs").resolve(),
             "运行目录必须位于 outputs 的子目录")
    # 图像预处理实现目前只支持 RGB、letterbox 和双线性插值。
    _require(p["color_mode"] == "RGB" and p["resize_mode"] == "letterbox"
             and p["interpolation"] == "bilinear", "当前仅支持 RGB + letterbox + bilinear")
    _require(all(32 <= v <= 512 for v in p["input_size"]), "输入尺寸必须在 32–512 内")
    _require(all(0 <= v <= 255 for v in p["padding_value"]), "填充值越界")
    _require(p["scale"] > 0 and all(v > 0 for v in p["std"]), "scale/std 必须为正")
    _require(all(0 <= v <= 1 for v in p["mean"]), "mean 必须在 [0,1]")
    # 交通标志左右语义不能互换，因此水平翻转被硬性禁止；其余增强参数控制范围。
    a = p["augmentation"]
    _require(not a["horizontal_flip"], "交通标志禁止默认水平翻转")
    _require(0 <= a["brightness"] <= 1 and 0 <= a["contrast"] <= 1
             and 0 <= a["rotation_degrees"] <= 15 and 0 <= a["blur_probability"] <= 1
             and a["blur_radius"] >= 0, "增强参数越界")
    # 模型实现范围：仅两种结构、VGG 轻量头固定、ResNet 步幅 1/2、必须从头训练。
    _require(m["name"] in ("vgg11", "resnet18"), "当前只支持两种计划模型")
    _require(m["vgg_head"]["pool_size"] == [1, 1]
             and m["vgg_head"]["hidden_dims"] == [256]
             and m["vgg_head"]["dropout"] == 0.5, "当前轻量分类头固定，结构变更需扩展合同")
    _require(m["resnet_stem_pool_stride"] in (1, 2), "ResNet18 首个 MaxPool 步幅必须为 1 或 2")
    _require(m["name"] == "resnet18" or m["resnet_stem_pool_stride"] == 2,
             "ResNet18 首个 MaxPool 步幅不适用于 VGG11")
    _require(not m["pretrained"], "当前仅支持从头训练，不自动下载预训练权重")
    # 训练骨架当前只开放确定性 FP32、恒定学习率、无梯度累积和无早停。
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
    # 优化器参数边界：AdamW 用 betas/epsilon，Momentum 用 momentum；两者共用学习率和权重衰减。
    o = t["optimizer"]
    _require(o["name"] in ("adamw", "sgd") and o["learning_rate"] > 0
             and o["weight_decay"] >= 0 and o["epsilon"] > 0
             and all(0 <= b < 1 for b in o["betas"]) and 0 <= o["momentum"] < 1,
             "优化器参数无效")
    # 选型规则统一：验证 Accuracy 优先，Macro-F1 次之，严格大于才更新，平局保留最早轮。
    _require(s == {"primary": "val_accuracy", "secondary": "val_macro_f1",
                   "direction": "max", "tie_breaker": "earliest_epoch"}, "模型选择规则必须统一")
    # 运行时参数：设备格式、保存/日志间隔和线程数必须合法。
    _require(bool(re.fullmatch(r"cpu|gpu:\d+", r["device"])), "device 必须是 cpu 或 gpu:N")
    _require(r["checkpoint_every_epochs"] == 1 and r["step_log_every"] > 0, "保存/日志间隔无效")
    _require(r["cpu_threads"] > 0 and r["checkpoint_every_steps"] > 0, "线程/断点间隔必须为正整数")


def load_config(root: Path, model: str | None = None, override: str | Path | None = None) -> dict:
    """从 base.json 读取默认配置，按模型和覆盖配置合并后返回已校验的完整配置。"""
    # 基础配置必须先满足完整结构，再叠加本次覆盖。
    config = read_json(root / "configs/base.json")
    _shape(config, SCHEMA)
    if model is not None:
        # 命令行入口用参数固定模型；实验标识随模型名同步，避免配置与目录名混淆。
        _require(model in ("resnet18", "vgg11"), "未知模型")
        config["model"]["name"] = model
        config["experiment"].update(id=model.upper(), name=model)
    if override is not None:
        # 覆盖配置只允许改训练/预处理/运行时/模型，不能偷换数据集或清单。
        patch = read_json(root / override)
        _require(isinstance(patch, dict) and not set(patch) - {"training", "preprocess", "runtime", "model"},
                 "覆盖配置仅允许受支持的 training、preprocess、runtime、model 设置；两个模型必须共用固定数据清单")
        if "model" in patch:
            # 当前只开放 ResNet 的首个池化步幅实验，防止覆盖模型名或预训练开关。
            _require(config["model"]["name"] == "resnet18" and isinstance(patch["model"], dict)
                     and set(patch["model"]) == {"resnet_stem_pool_stride"},
                     "仅 ResNet18 允许覆盖 model.resnet_stem_pool_stride")
        # 运行目录由运行管理统一生成，覆盖配置不能改变产物根目录。
        _require(not isinstance(patch.get("runtime"), dict) or "output_root" not in patch["runtime"],
                 "覆盖配置不可更改产物目录")
        config = merge(config, patch)
    validate_config(config, SCHEMA, root)
    return config

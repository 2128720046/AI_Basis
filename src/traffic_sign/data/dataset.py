"""GTSRB 数据加载：固定清单驱动，统一确定性预处理与可选增强。"""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def letterbox(image: Image.Image, size: list[int], padding: list[int],
              interpolation: str) -> Image.Image:
    """等比缩放后居中填充，保留标志真实长宽比。"""
    target_w, target_h = size
    width, height = image.size
    scale = min(target_w / width, target_h / height)
    new_w = max(1, min(target_w, int(width * scale + 0.5)))
    new_h = max(1, min(target_h, int(height * scale + 0.5)))
    resample = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC}[interpolation]
    image = image.resize((new_w, new_h), resample)
    canvas = Image.new("RGB", (target_w, target_h), tuple(padding))
    canvas.paste(image, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return canvas


class Letterbox:
    """可序列化的 letterbox 变换，供多进程 DataLoader 使用。"""

    def __init__(self, size, padding, interpolation):
        self.size = size
        self.padding = padding
        self.interpolation = interpolation

    def __call__(self, image):
        return letterbox(image, self.size, self.padding, self.interpolation)


def build_transforms(config: dict, training: bool) -> transforms.Compose:
    preprocess = config["preprocess"]
    augment = preprocess["augmentation"]
    ops = []
    if training and augment["enabled"]:
        # 顺序与规范一致：亮度 → 对比度 → 旋转 → 高斯模糊；禁止水平翻转
        brightness = augment["brightness"]
        contrast = augment["contrast"]
        ops.append(transforms.ColorJitter(
            brightness=(1 - brightness, 1 + brightness),
            contrast=(1 - contrast, 1 + contrast)))
        ops.append(transforms.RandomRotation(
            augment["rotation_degrees"], fill=tuple(preprocess["padding_value"])))
        if augment["blur_probability"] > 0:
            ops.append(transforms.RandomApply(
                [transforms.GaussianBlur(3, sigma=(0.1, augment["blur_radius"]))],
                p=augment["blur_probability"]))
    ops.append(Letterbox(preprocess["input_size"], preprocess["padding_value"],
                         preprocess["interpolation"]))
    # ToTensor 同时完成 HWC→CHW 与乘 1/255，对应配置中的 preprocess.scale
    ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(tuple(preprocess["mean"]), tuple(preprocess["std"])))
    return transforms.Compose(ops)


class GTSRBDataset(Dataset):
    """返回 (image, label, sample_id)；图像 float32 CHW，标签 int64。"""

    def __init__(self, manifest: Path, root: Path, config: dict, training: bool = False):
        with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
            self.records = list(csv.DictReader(stream))
        self.root = Path(root)
        self.transform = build_transforms(config, training)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = Image.open(self.root / record["relative_path"]).convert("RGB")
        return (self.transform(image), int(record["label"]), record["sample_id"])


def build_loaders(config: dict, root: Path, training: bool = True):
    """生成 train/val/test 三个 DataLoader；验证与测试不 shuffle。"""
    dataset = config["dataset"]
    batch_size = config["training"]["batch_size"]
    workers = config["training"]["num_workers"]
    root = Path(root)
    splits = {
        split: GTSRBDataset(root / dataset[f"{split}_manifest"], root / dataset["root"],
                            config, training=(training and split == "train"))
        for split in ("train", "val", "test")
    }
    common = {"num_workers": workers, "pin_memory": False}
    loaders = {
        "train": DataLoader(splits["train"], batch_size=batch_size, shuffle=True,
                            drop_last=config["training"]["drop_last"], **common),
        "val": DataLoader(splits["val"], batch_size=batch_size, shuffle=False, **common),
        "test": DataLoader(splits["test"], batch_size=batch_size, shuffle=False, **common),
    }
    return loaders, splits

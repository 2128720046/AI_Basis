"""Paddle 数据加载：固定清单和统一的 PIL 预处理。"""
from __future__ import annotations
import csv
import hashlib
import io
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from paddle.io import BatchSampler, DataLoader, Dataset


def replay_seed(seed, epoch, index, purpose):
    payload = f"traffic-sign-v1:{seed}:{epoch}:{index}:{purpose}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


class EpochBatchSampler(BatchSampler):
    """轮次决定完整排列，游标仅跳过已提交批次，不读取或增强跳过的图片。"""
    def __init__(self, dataset, batch_size, seed):
        super().__init__(dataset=dataset, batch_size=batch_size, shuffle=False, drop_last=False)
        self.dataset, self.seed = dataset, seed
        self.epoch, self.start_batch = 1, 0

    def set_epoch(self, epoch, start_batch=0):
        if not 0 <= start_batch <= self.total_batches:
            raise ValueError("断点批次游标越界")
        self.epoch, self.start_batch = epoch, start_batch
        self.dataset.epoch = epoch

    @property
    def total_batches(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        random.Random(replay_seed(self.seed, self.epoch, 0, "sampler")).shuffle(indices)
        for start in range(self.start_batch * self.batch_size, len(indices), self.batch_size):
            yield indices[start:start + self.batch_size]

    def __len__(self):
        return self.total_batches - self.start_batch


def letterbox(image, size, padding, interpolation):
    target_w, target_h = size
    width, height = image.size
    scale = min(target_w / width, target_h / height)
    new_w = max(1, min(target_w, int(width * scale + 0.5)))
    new_h = max(1, min(target_h, int(height * scale + 0.5)))
    image = image.resize((new_w, new_h), {"bilinear": Image.Resampling.BILINEAR}[interpolation])
    canvas = Image.new("RGB", (target_w, target_h), tuple(padding))
    canvas.paste(image, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return canvas


class ImageTransform:
    """RGB → letterbox → 顺序增强 → 配置缩放/归一化 → float32 CHW。"""
    def __init__(self, config, training):
        self.settings, self.training = config["preprocess"], training

    def __call__(self, image, rng=None):
        rng = rng or random
        p = self.settings
        image = letterbox(image.convert("RGB"), p["input_size"], p["padding_value"], p["interpolation"])
        a = p["augmentation"]
        if self.training and a["enabled"]:
            image = ImageEnhance.Brightness(image).enhance(rng.uniform(1-a["brightness"], 1+a["brightness"]))
            image = ImageEnhance.Contrast(image).enhance(rng.uniform(1-a["contrast"], 1+a["contrast"]))
            image = image.rotate(rng.uniform(-a["rotation_degrees"], a["rotation_degrees"]),
                                 resample=Image.Resampling.BILINEAR, fillcolor=tuple(p["padding_value"]))
            if rng.random() < a["blur_probability"]:
                image = image.filter(ImageFilter.GaussianBlur(a["blur_radius"]))
        pixels = np.asarray(image, dtype=np.float32) * np.float32(p["scale"])
        pixels = (pixels - np.asarray(p["mean"], dtype=np.float32)) / np.asarray(p["std"], dtype=np.float32)
        return np.ascontiguousarray(pixels.transpose(2, 0, 1))


def build_transforms(config, training):
    return ImageTransform(config, training)


class GTSRBDataset(Dataset):
    def __init__(self, manifest, root, config, training=False):
        super().__init__()
        with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
            self.records = list(csv.DictReader(stream))
        if not self.records:
            raise ValueError(f"清单为空: {manifest}")
        self.root = Path(root)
        self.transform = build_transforms(config, training)
        self.seed, self.epoch = config["training"]["seed"], 1
        # 在线程预取启动前检查，避免坏图/缺图令后台加载线程异常并挂起主循环。
        for index, record in enumerate(self.records, start=1):
            path = self.root / record["relative_path"]
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != record["file_sha256"]:
                raise ValueError(f"图片哈希与清单不一致: {path}")
            with Image.open(io.BytesIO(payload)) as image:
                image.load()
            if index % 2000 == 0 or index == len(self.records):
                print(f"图片核验 {Path(manifest).name}: {index}/{len(self.records)}", flush=True)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.root / record["relative_path"]) as image:
            rng = random.Random(replay_seed(self.seed, self.epoch, index, "augmentation"))
            pixels = self.transform(image, rng)
        return pixels, np.int64(record["label"]), record["sample_id"]


def seed_worker(worker_id):
    random.seed(int(np.random.get_state()[1][0]))


def build_loaders(config, root, training=True, manifest_root=None, requested_splits=None):
    d, t = config["dataset"], config["training"]
    root = Path(root)
    requested_splits = requested_splits or (("train", "val") if training else ("val", "test"))
    splits = {}
    for split in requested_splits:
        manifest = Path(manifest_root) / f"{split}.csv" if manifest_root else root / d[f"{split}_manifest"]
        splits[split] = GTSRBDataset(manifest, root / d["root"], config, training and split == "train")
    loaders = {}
    for split, samples in splits.items():
        if training and split == "train":
            sampler = EpochBatchSampler(samples, t["batch_size"], t["seed"])
            loaders[split] = DataLoader(samples, batch_sampler=sampler,
                num_workers=t["num_workers"], worker_init_fn=seed_worker, return_list=True)
        else:
            loaders[split] = DataLoader(samples, batch_size=t["batch_size"], shuffle=False,
                drop_last=False, num_workers=t["num_workers"], return_list=True)
    return loaders, splits

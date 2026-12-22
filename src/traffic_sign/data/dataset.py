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
    """根据全局种子、轮次、样本/批次索引和用途派生稳定的 32 位随机种子。"""
    # 把全部上下文编码进哈希，避免不同轮次或不同用途复用同一随机序列。
    payload = f"traffic-sign-v1:{seed}:{epoch}:{index}:{purpose}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


class EpochBatchSampler(BatchSampler):
    """轮次决定完整排列，游标仅跳过已提交批次，不读取或增强跳过的图片。"""
    def __init__(self, dataset, batch_size, seed):
        """保存数据集和种子；初始为第 1 轮、从第 0 个批次开始。"""
        super().__init__(dataset=dataset, batch_size=batch_size, shuffle=False, drop_last=False)
        self.dataset, self.seed = dataset, seed
        # epoch 用于重建本轮排列；start_batch 用于恢复时跳过已提交批次。
        self.epoch, self.start_batch = 1, 0

    def set_epoch(self, epoch, start_batch=0):
        """设置当前轮次和起始批次游标，并把 epoch 同步给数据集以重建增强种子。"""
        if not 0 <= start_batch <= self.total_batches:
            raise ValueError("断点批次游标越界")
        self.epoch, self.start_batch = epoch, start_batch
        self.dataset.epoch = epoch

    @property
    def total_batches(self):
        """向上取整的批次数；最后一批即使不足 batch_size 也保留。"""
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        """按本轮种子打乱完整索引，再从 start_batch 开始逐批产出。"""
        # 先构造完整排列，保证恢复前后每个 epoch 的样本顺序完全一致。
        indices = list(range(len(self.dataset)))
        random.Random(replay_seed(self.seed, self.epoch, 0, "sampler")).shuffle(indices)
        # 跳过已提交批次对应的索引区间，不读取也不增强这些图片。
        for start in range(self.start_batch * self.batch_size, len(indices), self.batch_size):
            yield indices[start:start + self.batch_size]

    def __len__(self):
        """返回从当前游标开始还剩多少批次。"""
        return self.total_batches - self.start_batch


def letterbox(image, size, padding, interpolation):
    """等比缩放图片并居中填充到目标尺寸，避免直接拉伸造成形变。"""
    target_w, target_h = size
    width, height = image.size
    # 取宽高约束中较小的缩放比例，确保整张图都能放进目标画布。
    scale = min(target_w / width, target_h / height)
    # floor(x + 0.5)：四舍五入到整数像素，并保证宽高至少为 1、不超过目标尺寸。
    new_w = max(1, min(target_w, int(width * scale + 0.5)))
    new_h = max(1, min(target_h, int(height * scale + 0.5)))
    image = image.resize((new_w, new_h), {"bilinear": Image.Resampling.BILINEAR}[interpolation])
    canvas = Image.new("RGB", (target_w, target_h), tuple(padding))
    # //2 居中粘贴；宽高差为奇数时多出的 1 像素落在右侧或下侧。
    canvas.paste(image, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return canvas


class ImageTransform:
    """RGB → letterbox → 顺序增强 → 配置缩放/归一化 → float32 CHW。"""
    def __init__(self, config, training):
        """保存预处理参数和训练/推理模式；只有训练模式才允许随机增强。"""
        self.settings, self.training = config["preprocess"], training

    def __call__(self, image, rng=None):
        """把 PIL 图片转换成模型输入，返回 HWC 转为 CHW 的 float32 数组。"""
        # 未传 rng 时使用 Python 全局随机源；训练数据集会传入按样本派生的独立 rng。
        rng = rng or random
        p = self.settings
        # 所有模式都先转 RGB 并做同样的 letterbox，保证输入尺寸和比例一致。
        image = letterbox(image.convert("RGB"), p["input_size"], p["padding_value"], p["interpolation"])
        a = p["augmentation"]
        if self.training and a["enabled"]:
            # 增强顺序固定：亮度 → 对比度 → 旋转 → 按概率高斯模糊。
            image = ImageEnhance.Brightness(image).enhance(rng.uniform(1-a["brightness"], 1+a["brightness"]))
            image = ImageEnhance.Contrast(image).enhance(rng.uniform(1-a["contrast"], 1+a["contrast"]))
            image = image.rotate(rng.uniform(-a["rotation_degrees"], a["rotation_degrees"]),
                                 resample=Image.Resampling.BILINEAR, fillcolor=tuple(p["padding_value"]))
            if rng.random() < a["blur_probability"]:
                image = image.filter(ImageFilter.GaussianBlur(a["blur_radius"]))
        # 先缩放到配置比例，再按通道做 (x - mean) / std；验证/测试/推理不走增强。
        pixels = np.asarray(image, dtype=np.float32) * np.float32(p["scale"])
        pixels = (pixels - np.asarray(p["mean"], dtype=np.float32)) / np.asarray(p["std"], dtype=np.float32)
        # PIL 输出 HWC，模型需要 NCHW 中的单张 CHW；contiguous 让底层内存连续。
        return np.ascontiguousarray(pixels.transpose(2, 0, 1))


def build_transforms(config, training):
    """创建与训练/评估/推理共用的预处理对象。"""
    return ImageTransform(config, training)


class GTSRBDataset(Dataset):
    """按固定 CSV 清单读取图片，并返回 (像素数组, 标签, sample_id) 三元组。"""
    def __init__(self, manifest, root, config, training=False):
        """读取清单、初始化预处理，并在 DataLoader 预取启动前完成图片自检。"""
        super().__init__()
        with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
            self.records = list(csv.DictReader(stream))
        if not self.records:
            raise ValueError(f"清单为空: {manifest}")
        # root 是 data/gtsrb；transform 只在训练且处理 train 子集时才启用增强。
        self.root = Path(root)
        self.transform = build_transforms(config, training)
        # epoch 会由采样器更新，用于为每个 epoch 派生不同的增强种子。
        self.seed, self.epoch = config["training"]["seed"], 1
        # 在线程预取启动前检查，避免坏图/缺图令后台加载线程异常并挂起主循环。
        for index, record in enumerate(self.records, start=1):
            path = self.root / record["relative_path"]
            payload = path.read_bytes()
            # 文件字节哈希必须与清单一致，防止图片被替换或损坏。
            if hashlib.sha256(payload).hexdigest() != record["file_sha256"]:
                raise ValueError(f"图片哈希与清单不一致: {path}")
            # 只打开还不够，必须 load() 完整解码，尽早发现截断或损坏的图片。
            with Image.open(io.BytesIO(payload)) as image:
                image.load()
            if index % 2000 == 0 or index == len(self.records):
                print(f"图片核验 {Path(manifest).name}: {index}/{len(self.records)}", flush=True)

    def __len__(self):
        """返回清单中的样本总数。"""
        return len(self.records)

    def __getitem__(self, index):
        """读取一张图并按样本种子构造增强，保证同轮同索引结果可复现。"""
        record = self.records[index]
        with Image.open(self.root / record["relative_path"]) as image:
            # 每张图独立使用 replay_seed，避免多 worker 调度顺序影响增强结果。
            rng = random.Random(replay_seed(self.seed, self.epoch, index, "augmentation"))
            pixels = self.transform(image, rng)
        # 标签转为 int64；返回 sample_id 便于评估结果回溯到原始样本。
        return pixels, np.int64(record["label"]), record["sample_id"]


def seed_worker(worker_id):
    """DataLoader 子进程初始化：用 NumPy 初始状态派生 Python random 种子。"""
    random.seed(int(np.random.get_state()[1][0]))


def build_loaders(config, root, training=True, manifest_root=None, requested_splits=None):
    """按配置创建数据加载器；训练集使用可恢复采样器，验证/测试保持固定顺序。"""
    d, t = config["dataset"], config["training"]
    root = Path(root)
    # 默认训练创建 train/val，评估/推理创建 val/test；调用方也可显式指定。
    requested_splits = requested_splits or (("train", "val") if training else ("val", "test"))
    splits = {}
    for split in requested_splits:
        # manifest_root 指向运行快照 inputs；为空时读取仓库当前 metadata 清单。
        manifest = Path(manifest_root) / f"{split}.csv" if manifest_root else root / d[f"{split}_manifest"]
        # 只有训练模式处理 train 子集时才开启随机增强。
        splits[split] = GTSRBDataset(manifest, root / d["root"], config, training and split == "train")
    loaders = {}
    for split, samples in splits.items():
        if training and split == "train":
            # 训练集使用自定义采样器，实现逐轮确定排列和断点批次游标。
            sampler = EpochBatchSampler(samples, t["batch_size"], t["seed"])
            loaders[split] = DataLoader(samples, batch_sampler=sampler,
                num_workers=t["num_workers"], worker_init_fn=seed_worker, return_list=True)
        else:
            # 验证/测试不 shuffle、不丢最后一批，保证每次评估遍历相同完整数据。
            loaders[split] = DataLoader(samples, batch_size=t["batch_size"], shuffle=False,
                drop_last=False, num_workers=t["num_workers"], return_list=True)
    return loaders, splits

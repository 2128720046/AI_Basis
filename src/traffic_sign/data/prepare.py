"""从本地 GTSRB 原始目录生成固定元信息：标签映射、三份清单与数据统计。

只依赖标准库，不导入训练框架。用法（仓库根目录）：
    python -m traffic_sign.data.prepare
    python -m traffic_sign.data.prepare --experiment E01
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from traffic_sign.config import load_config

COLUMNS = ["sample_id", "relative_path", "label", "track_id", "file_sha256"]

CLASS_NAMES = [
    ("Speed limit 20 km/h", "限速20公里/小时"),
    ("Speed limit 30 km/h", "限速30公里/小时"),
    ("Speed limit 50 km/h", "限速50公里/小时"),
    ("Speed limit 60 km/h", "限速60公里/小时"),
    ("Speed limit 70 km/h", "限速70公里/小时"),
    ("Speed limit 80 km/h", "限速80公里/小时"),
    ("End of speed limit 80 km/h", "解除限速80"),
    ("Speed limit 100 km/h", "限速100公里/小时"),
    ("Speed limit 120 km/h", "限速120公里/小时"),
    ("No passing", "禁止超车"),
    ("No passing over 3.5t", "禁止3.5吨以上货车超车"),
    ("Right-of-way at intersection", "右方来车先行"),
    ("Priority road", "干道优先"),
    ("Yield", "让行"),
    ("Stop", "停车让行"),
    ("No vehicles", "禁止机动车通行"),
    ("No vehicles over 3.5t", "禁止3.5吨以上货车通行"),
    ("No entry", "禁止驶入"),
    ("General caution", "注意危险"),
    ("Dangerous curve left", "左侧危险弯道"),
    ("Dangerous curve right", "右侧危险弯道"),
    ("Double curve", "连续弯道"),
    ("Bumpy road", "路面不平"),
    ("Slippery road", "易滑路面"),
    ("Road narrows right", "右侧道路变窄"),
    ("Road work", "前方施工"),
    ("Traffic signals", "前方信号灯"),
    ("Pedestrians", "注意行人"),
    ("Children crossing", "注意儿童"),
    ("Bicycles crossing", "注意自行车"),
    ("Beware ice or snow", "注意冰雪"),
    ("Wild animals crossing", "注意野生动物"),
    ("End of all limits", "解除所有限速与超车限制"),
    ("Turn right ahead", "前方右转"),
    ("Turn left ahead", "前方左转"),
    ("Ahead only", "直行"),
    ("Go straight or right", "直行或右转"),
    ("Go straight or left", "直行或左转"),
    ("Keep right", "靠右行驶"),
    ("Keep left", "靠左行驶"),
    ("Roundabout mandatory", "环岛行驶"),
    ("End of no passing", "解除禁止超车"),
    ("End of no passing over 3.5t", "解除3.5吨以上货车超车禁令"),
]

SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def parse_sample(filename: str) -> tuple[int, int, int]:
    """解析 GTSRB 文件名 {class:05d}_{track:05d}_{frame:05d}.png，返回 (class_id, track_id, frame_id)。"""
    parts = Path(filename).stem.split("_")
    if len(parts) != 3:
        raise ValueError(f"文件名不符合 GTSRB 规范: {filename}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def hash_many(paths: list[Path], workers: int = 16) -> dict[Path, str]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        digests = list(pool.map(file_sha256, paths))
    return dict(zip(paths, digests))


def build_train(root: Path, rows: list[dict], excluded: list[dict],
                digests: dict[Path, str]) -> list[dict]:
    samples = []
    for row in rows:
        relative = Path(row["Path"]).as_posix()
        target = root / relative
        if not target.is_file():
            excluded.append({"sample_id": relative, "split": "train", "reason": "missing_file"})
            continue
        class_id, track_id, frame_id = parse_sample(Path(relative).name)
        if int(row["ClassId"]) != class_id:
            excluded.append({"sample_id": relative, "split": "train", "reason": "label_mismatch"})
            continue
        samples.append({
            "sample_id": f"train_{Path(relative).stem}",
            "relative_path": relative,
            "label": class_id,
            "track_key": f"{class_id}:{track_id}",
            "track_id": f"{class_id}:{track_id}",
            "frame_id": frame_id,
            "file_sha256": digests[target],
        })
    return samples


def build_test(root: Path, rows: list[dict], excluded: list[dict],
               digests: dict[Path, str]) -> list[dict]:
    samples = []
    for row in rows:
        relative = Path(row["Path"]).as_posix()
        target = root / relative
        if not target.is_file():
            excluded.append({"sample_id": relative, "split": "test", "reason": "missing_file"})
            continue
        samples.append({
            "sample_id": f"test_{Path(relative).stem}",
            "relative_path": relative,
            "label": int(row["ClassId"]),
            "track_key": "",
            "track_id": "",
            "file_sha256": digests[target],
        })
    return samples


def stratified_group_split(samples: list[dict], seed: int, fraction: float):
    """每个类别内部按 track 整组抽样，验证集约占 fraction，且每类两侧都非空。"""
    rng = random.Random(seed)
    by_class = defaultdict(lambda: defaultdict(list))
    for sample in samples:
        by_class[sample["label"]][sample["track_key"]].append(sample)

    train, val = [], []
    for class_id in sorted(by_class):
        groups = by_class[class_id]
        keys = sorted(groups)
        rng.shuffle(keys)
        n_val = round(len(keys) * fraction)
        n_val = min(max(n_val, 1), len(keys) - 1) if len(keys) > 1 else 0
        for index, key in enumerate(keys):
            (val if index < n_val else train).extend(groups[key])
    return train, val


def drop_cross_split_duplicates(splits: dict[str, list[dict]], excluded: list[dict]):
    """同一图片字节只允许出现在一个子集；按 test > val > train 保留，其余记为排除。"""
    owner = {}
    for split in ("train", "val", "test"):
        for sample in splits[split]:
            digest = sample["file_sha256"]
            current = owner.get(digest)
            if current is None:
                owner[digest] = split
            elif SPLIT_PRIORITY[split] > SPLIT_PRIORITY[current]:
                owner[digest] = split

    for split in ("train", "val", "test"):
        kept = []
        for sample in splits[split]:
            if owner[sample["file_sha256"]] == split:
                kept.append(sample)
            else:
                excluded.append({"sample_id": sample["sample_id"], "split": split,
                                 "reason": "duplicate_image_hash"})
        splits[split] = kept


def write_manifest(path: Path, samples: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        for sample in sorted(samples, key=lambda s: s["sample_id"]):
            writer.writerow({key: sample[key] for key in COLUMNS})


def tree_digest(samples_by_split: dict[str, list[dict]]) -> str:
    digest = hashlib.sha256()
    for split in ("train", "val", "test"):
        for sample in sorted(samples_by_split[split], key=lambda s: s["relative_path"]):
            digest.update(f"{sample['relative_path']}\0{sample['file_sha256']}\n".encode())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".", help="仓库根目录")
    parser.add_argument("--experiment", default="E01", help="用于读取划分种子的实验")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    config = load_config(root, args.experiment)
    dataset = config["dataset"]
    data_root = root / dataset["root"]
    seed = dataset["split_seed"]
    fraction = dataset["validation_fraction"]

    train_csv = data_root / "Train.csv"
    test_csv = data_root / "Test.csv"
    if not train_csv.is_file() or not test_csv.is_file():
        raise SystemExit(f"未找到 {train_csv} 或 {test_csv}，请先准备数据")

    excluded: list[dict] = []
    official_train = read_rows(train_csv)
    official_test = read_rows(test_csv)
    targets = [data_root / Path(row["Path"]).as_posix() for row in official_train + official_test]
    digests = hash_many([path for path in targets if path.is_file()])
    train_samples = build_train(data_root, official_train, excluded, digests)
    test_samples = build_test(data_root, official_test, excluded, digests)

    train_split, val_split = stratified_group_split(train_samples, seed, fraction)
    splits = {"train": train_split, "val": val_split, "test": test_samples}
    drop_cross_split_duplicates(splits, excluded)

    # 自检：同一 (class, track) 不得同时出现在 train 和 val 中
    train_tracks = {s["track_key"] for s in splits["train"]}
    val_tracks = {s["track_key"] for s in splits["val"]}
    leaked = train_tracks & val_tracks
    if leaked:
        raise SystemExit(f"track 泄漏：{len(leaked)} 组同时出现在 train 和 val，"
                         f"例如 {sorted(leaked)[:3]}")

    for split, samples in splits.items():
        labels = {sample["label"] for sample in samples}
        missing = set(range(43)) - labels
        if missing:
            raise SystemExit(f"{split} 缺少类别: {sorted(missing)}")

    metadata = root / "metadata"
    label_rows = [{"class_id": i, "name_en": en, "name_zh": zh}
                  for i, (en, zh) in enumerate(CLASS_NAMES)]
    (metadata / "label_map.json").write_text(
        json.dumps(label_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for split, samples in splits.items():
        write_manifest(metadata / f"splits/{split}.csv", samples)

    counts = {split: len(samples) for split, samples in splits.items()}
    class_counts = {}
    for split, samples in splits.items():
        counter = Counter(sample["label"] for sample in samples)
        class_counts[split] = {str(i): counter[i] for i in range(43)}

    summary = {
        "source_url": "https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign",
        "acquired_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "archive_sha256": tree_digest(splits),
        "archive_note": "kagglehub 解压目录快照哈希（官方未保留原始压缩包）",
        "official_counts": {"train": len(official_train), "test": len(official_test)},
        "split_algorithm": (f"按 (class_id, original_track_id) 整组分层抽样；"
                            f"每个类别内部验证集比例 {fraction}；随机种子 {seed}"),
        "split_seed": seed,
        "validation_fraction": fraction,
        "counts": counts,
        "class_counts": class_counts,
        "excluded_samples": excluded,
    }
    (metadata / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"train={counts['train']} val={counts['val']} test={counts['test']} "
          f"excluded={len(excluded)}")
    print(f"元信息已写入 {metadata}")


if __name__ == "__main__":
    main()

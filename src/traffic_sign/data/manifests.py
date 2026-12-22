"""Validate fixed dataset indexes without importing a training framework."""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

from traffic_sign.config import ContractError, read_json, relative_path


COLUMNS = ["sample_id", "relative_path", "label", "track_id", "file_sha256"]


def validate_inputs(root: Path, config: dict) -> dict[str, Path]:
    """校验标签、清单和数据统计的一致性，返回数据文件名到实际路径的映射。"""
    dataset = config["dataset"]
    # 这 5 个文件是后续运行快照和追溯的基础，必须全部存在。
    files = {"label_map.json": relative_path(root, dataset["label_map"]),
             "dataset_summary.json": relative_path(root, dataset["summary"])}
    files.update({f"{split}.csv": relative_path(root, dataset[f"{split}_manifest"])
                  for split in ("train", "val", "test")})
    for path in files.values():
        if not path.is_file():
            raise ContractError(f"数据准备未完成，缺少: {path}")
    # 标签映射必须严格覆盖 0–42，且中英文名称都非空。
    labels = read_json(files["label_map.json"])
    if (not isinstance(labels, list) or len(labels) != 43
            or any(not isinstance(item, dict) for item in labels)
            or [item.get("class_id") for item in labels] != list(range(43))
            or any(type(item.get("class_id")) is not int for item in labels)
            or any(not isinstance(item.get(key), str) or not item[key].strip()
                   for item in labels for key in ("name_en", "name_zh"))):
        raise ContractError("标签映射必须按 0–42 排列，且包含中英文名称")
    # 全局去重集合；hash_splits 记录每个图片哈希属于哪个子集，用于发现跨子集重复。
    all_ids, all_paths, hash_splits, tracks = set(), set(), {}, {}
    # counts 保存每个子集样本数，expected_class_counts 保存逐类数量。
    counts, expected_class_counts = {}, {}
    for split in ("train", "val", "test"):
        class_counts = Counter()
        tracks[split] = set()
        with files[f"{split}.csv"].open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != COLUMNS:
                raise ContractError(f"{split} 清单表头必须为 {COLUMNS}")
            for row_number, row in enumerate(reader, start=2):
                # 多列/少列都会使 DictReader 出现 None 键或缺失值，必须立即拒绝。
                if None in row or any(row.get(key) is None for key in COLUMNS):
                    raise ContractError(f"{split}:{row_number} CSV 列数错误")
                sample, path, track = row["sample_id"], row["relative_path"], row["track_id"]
                # sample_id 和 relative_path 在三个子集内都必须是全局唯一的。
                if not sample.strip() or sample in all_ids or path in all_paths:
                    raise ContractError(f"{split}:{row_number} 样本 ID/路径为空或重复")
                relative_path(root, path)
                try:
                    label = int(row["label"])
                except ValueError as exc:
                    raise ContractError(f"{split}:{row_number} 标签不是整数") from exc
                if not 0 <= label < 43 or (split != "test" and not track.strip()):
                    raise ContractError(f"{split}:{row_number} 标签越界或缺少 track")
                digest = row["file_sha256"].lower()
                if not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ContractError(f"{split}:{row_number} SHA256 格式错误")
                # 同一图片内容不能同时出现在 train、val、test 中。
                if digest in hash_splits and hash_splits[digest] != split:
                    raise ContractError(f"跨子集重复图片哈希: {split}:{row_number}")
                all_ids.add(sample); all_paths.add(path); hash_splits[digest] = split
                class_counts[label] += 1
                if track:
                    tracks[split].add(track)
        # 每个子集都必须覆盖全部 43 类，避免某些类别完全缺失却未被发现。
        if set(class_counts) != set(range(43)):
            raise ContractError(f"{split} 必须覆盖全部 43 类")
        counts[split] = sum(class_counts.values())
        expected_class_counts[split] = {str(k): class_counts[k] for k in range(43)}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        # 同一 track 的连续帧不能同时属于两个子集，否则验证/测试会被近重复帧污染。
        if tracks[left] & tracks[right]:
            raise ContractError(f"{left}/{right} 存在 track 泄漏")
    # 最后检查数据来源、原始包哈希、划分种子和统计数字，防止清单与 summary 不一致。
    summary = read_json(files["dataset_summary.json"])
    required = {"source_url", "acquired_at_utc", "archive_sha256", "split_algorithm",
                "split_seed", "counts", "class_counts", "excluded_samples"}
    if not isinstance(summary, dict) or not required <= summary.keys():
        raise ContractError(f"数据统计缺少必需字段: {sorted(required)}")
    if summary["split_seed"] != dataset["split_seed"] or summary["counts"] != counts:
        raise ContractError("数据统计的划分种子/样本数与配置或清单不一致")
    if summary["class_counts"] != expected_class_counts or not isinstance(summary["excluded_samples"], list):
        raise ContractError("逐类统计与清单不一致，或排除样本格式错误")
    if not all(isinstance(summary[k], str) and summary[k].strip()
               for k in ("source_url", "acquired_at_utc", "split_algorithm")):
        raise ContractError("数据来源、获取时间与划分算法不能为空")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", str(summary["archive_sha256"])):
        raise ContractError("原始数据包 SHA256 格式错误")
    return files

"""Prepare auditable runs and summarize artifacts; this module never trains."""
# 运行管理只负责准备可审计目录、采集源码/环境快照和汇总索引，不执行模型训练。

from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile

from traffic_sign.config import ContractError, json_hash, read_json, relative_path
from traffic_sign.data.manifests import validate_inputs


# SOURCE_PATHS: 采集 Git 状态与源码指纹时关注的目录/文件白名单范围。
SOURCE_PATHS = ["src", "scripts", "configs", "metadata", "tests", "pyproject.toml", "requirements.txt"]
# INDEX_COLUMNS: outputs/run_index.csv 的固定列顺序，供人工查看与后续检索。
INDEX_COLUMNS = ["experiment_id", "run_id", "owner", "status", "config_sha256", "git_commit",
                 "best_epoch", "val_accuracy", "val_macro_precision", "val_macro_recall",
                 "val_macro_f1", "elapsed_seconds", "run_path"]


def timestamp() -> str:
    """返回秒级精度的 UTC ISO-8601 时间字符串，用于所有运行元数据。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_hash(path: Path) -> str:
    """分块计算文件 SHA-256 十六进制摘要。

    参数:
        path: 待计算摘要的本地文件路径。
    返回:
        str: 完整的 64 位十六进制 SHA-256 字符串。
    """
    # digest 累积分块哈希；每次读取 1 MiB，避免大文件一次性占满内存。
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        # chunk: 当前读取的二进制数据块；读到空字节串时迭代结束。
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value):
    """把对象以 UTF-8 缩进 JSON 原子写入目标路径。

    参数:
        path: 目标 JSON 文件路径，父目录需已存在。
        value: 可被 json.dumps 序列化的 Python 对象；不允许 NaN/Inf。
    返回:
        None。先写同目录临时文件、fsync，再 os.replace 原子替换。
    """
    # temporary: 与目标同目录的临时文件，保证替换发生在同一文件系统内。
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            # ensure_ascii=False 保留中文；indent=2 方便人工阅读；末尾加换行。
            stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        # 正常替换后临时文件已消失；异常时清理残留。
        temporary.unlink(missing_ok=True)


@contextmanager
def run_lock(run_dir):
    """进程退出后由操作系统释放；避免同时执行或恢复同一个运行。"""
    # 对单次运行目录加非阻塞独占锁，防止并发训练或恢复。
    # run_dir: 被锁定的运行目录；进入时加锁，退出或进程结束时由操作系统自动释放。
    # 异常: 锁已被其他训练进程占用时抛出 ContractError。
    # 以 a+b 打开隐藏锁文件 .run.lock；文件至少写入一个字节，供通配/按字节锁使用。
    with (run_dir / ".run.lock").open("a+b") as stream:
        if stream.seek(0, 2) == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                # Windows 使用 msvcrt 非阻塞锁定首字节；失败立即抛出 OSError。
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                # POSIX 使用 flock 独占非阻塞锁。
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ContractError("该运行仍被训练进程占用，请先结束原进程后再恢复") from exc
        try:
            # 把锁交给 with 块中的调用方；调用方结束后再执行 finally 解锁。
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                # 解除首字节锁；即使调用方异常也必须释放，防止目录永久死锁。
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def source_fingerprints(root):
    """计算源码、配置、测试与依赖清单的逐文件 SHA-256 指纹。

    参数:
        root: 仓库根目录 Path。
    返回:
        dict[str, str]: 仓库相对 POSIX 路径到文件 SHA-256 的映射。
    """
    # 遍历四个代码/配置目录，排除字节码缓存目录；再补充两个依赖清单（若存在）。
    # p 为当前遍历到的文件路径。
    paths = [p for name in ("src", "scripts", "configs", "tests")
             for p in (root / name).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    paths += [root / name for name in ("requirements.txt", "pyproject.toml") if (root / name).is_file()]
    # 按相对路径建立稳定键，哈希内容用于检测准备后代码是否被修改。
    return {p.relative_to(root).as_posix(): file_hash(p) for p in paths}


def training_source(fingerprints):
    """从完整源码指纹中筛选影响训练可复现性的文件。

    参数:
        fingerprints: source_fingerprints 返回的路径到哈希映射。
    返回:
        dict[str, str]: 仅包含 src/scripts 下文件及依赖清单的指纹子集。
    """
    # name 为相对路径；只保留训练代码/脚本和依赖版本来源，忽略测试、报告等非训练文件。
    return {name: digest for name, digest in fingerprints.items()
            if name.startswith(("src/", "scripts/")) or name in ("requirements.txt", "pyproject.toml")}


def capture_source(root: Path, *, require_clean: bool = True) -> dict:
    """采集 Git 提交、工作区状态和源码指纹，形成可审计的来源快照。

    参数:
        root: 仓库根目录。
        require_clean: 为 True 时，源码范围内存在未提交修改就拒绝。
    返回:
        dict: 包含 git_commit、dirty、source_paths、git_status、untracked_files、
            working_tree_diff 和 file_sha256 的来源信息。
    异常:
        ContractError: Git 不可用、不是已提交仓库或 require_clean 时工作区不干净。
    """
    def git(*args):
        """执行 Git 子命令并返回标准输出文本。

        参数:
            *args: 传给 git 的参数列表。
        返回:
            str: 去除首尾空白的 stdout。
        """
        try:
            # result: 执行结果对象，保留 stderr 与返回码以便统一抛出业务错误。
            result = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                                    encoding="utf-8", errors="replace", check=False)
        except OSError as exc:
            raise ContractError("运行准备要求 Git 可用") from exc
        if result.returncode:
            raise ContractError("正式运行要求 Git 仓库已有提交；请先检查并提交源码、配置和数据清单")
        return result.stdout.strip()

    # commit: 当前 HEAD 的完整提交哈希；status: 关键源码路径的 porcelain 状态行。
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain=v1", "--untracked-files=all", "--", *SOURCE_PATHS)
    if status and require_clean:
        raise ContractError("源码、配置、清单或测试存在未提交修改；请提交后再准备正式运行")
    # 组装可审计记录：未跟踪文件提取 porcelain "?? " 前缀后的路径，差异仅在脏工作区时采集。
    return {"git_commit": commit, "dirty": bool(status), "source_paths": SOURCE_PATHS,
            "git_status": status.splitlines(),
            "untracked_files": [line[3:] for line in status.splitlines() if line.startswith("?? ")],
            "working_tree_diff": git("diff", "HEAD", "--", *SOURCE_PATHS) if status else "",
            "file_sha256": source_fingerprints(root)}


def capture_environment() -> dict:
    """采集当前 Python 解释器与主要依赖包的版本快照。

    返回:
        dict: 采集时间、Python 版本/路径、平台、包版本映射及待训练器补充的 GPU 字段。
    """
    # packages: 依赖名到已安装版本字符串的映射；未安装的包显式记录为 None。
    packages = {}
    # name: 逐个查询的关键包名，覆盖训练、数组、图像处理、表格和绘图依赖。
    for name in ("paddlepaddle", "paddlepaddle-gpu", "numpy", "Pillow", "pandas",
                 "scikit-learn", "matplotlib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    # gpu/cuda/cudnn 先留空，由训练器在真正设置设备后补充；device_verified 表示尚未验证。
    return {"captured_at_utc": timestamp(), "python_version": sys.version,
            "python_executable": sys.executable, "platform": platform.platform(),
            "packages": packages, "gpu": None, "cuda": None, "cudnn": None,
            "device_verified": False, "memory_unit": "MiB",
            "note": "管理工具只记录可读取的包版本；训练器须补充并验证设备和GPU运行环境"}


def prepare_run(root: Path, config: dict, owner: str) -> Path:
    """冻结输入、配置、环境和源码快照，发布一个状态为 prepared 的新运行目录。

    参数:
        root: 仓库根目录。
        config: load_config 合并校验后的完整训练配置。
        owner: 运行负责人名称，不能为空或包含换行符。
    返回:
        Path: 新发布且包含冻结快照的 run 目录。
    异常:
        ContractError: 负责人无效、输入校验失败或目标目录已存在。
    """
    root = root.resolve()
    if not owner.strip() or "\n" in owner or "\r" in owner:
        raise ContractError("负责人不能为空或含换行")
    # inputs: validate_inputs 返回的五个固定输入文件路径；source: 当前 Git 与源码指纹快照。
    inputs = validate_inputs(root, config)
    source = capture_source(root, require_clean=False)
    # experiment_id: 配置中的实验标识；parent: 输出根下按模型名分组的父目录。
    experiment_id = config["experiment"]["id"]
    parent = relative_path(root, config["runtime"]["output_root"]) / config["model"]["name"]
    parent.mkdir(parents=True, exist_ok=True)
    # run_id: 实验 ID + UTC 时间 + 随机后缀，保证运行目录唯一且按时间可读。
    run_id = f"{experiment_id}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    target = parent / run_id
    # Build a complete prepared directory before publishing it in the run index.
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=parent) as temporary:
        # stage: 临时运行目录；全部文件写完后整体改名为 target，避免半成品对外可见。
        stage = Path(temporary) / "run"
        (stage / "inputs").mkdir(parents=True)
        # hashes: 复制后输入快照文件名到 SHA-256 的映射；name/path 为源输入清单项。
        hashes = {}
        for name, path in inputs.items():
            copyfile(path, stage / "inputs" / name)
            hashes[name] = file_hash(stage / "inputs" / name)
        # snapshot_config: 配置深拷贝，把数据集清单路径改指向运行目录内的冻结副本。
        snapshot_config = copy.deepcopy(config)
        # key 为配置字段名，name 为冻结输入文件名；两者一一替换为 inputs/ 相对路径。
        for key, name in (("label_map", "label_map.json"), ("summary", "dataset_summary.json"),
                          ("train_manifest", "train.csv"), ("val_manifest", "val.csv"),
                          ("test_manifest", "test.csv")):
            snapshot_config["dataset"][key] = f"inputs/{name}"
        # 在发布前用改写后的路径重新校验，确保冻结副本可独立通过输入契约。
        validate_inputs(stage, snapshot_config)
        # config_digest: 原始配置 JSON 规范化后的哈希，后续用于检测配置被改写。
        config_digest = json_hash(config)
        write_json(stage / "config.resolved.json", config)
        write_json(stage / "provenance.json", {"schema_version": 1, "config_sha256": config_digest,
                   "input_sha256": hashes, "source": source})
        write_json(stage / "environment.json", capture_environment())
        # now: 运行创建时间；run.json 先标记 prepared，真正开始时由训练器更新为 running。
        now = timestamp()
        write_json(stage / "run.json", {"schema_version": 1, "run_id": run_id,
                   "experiment_id": experiment_id, "kind": "formal", "owner": owner.strip(), "status": "prepared",
                   "created_at_utc": now, "started_at_utc": None, "finished_at_utc": None,
                   "parent_run_id": None, "error": None})
        # 首个事件记录准备完成及配置摘要，后续事件继续追加到同一 JSONL 文件。
        (stage / "events.jsonl").write_text(json.dumps({"timestamp_utc": now,
              "event": "prepared", "details": {"config_sha256": config_digest}},
              ensure_ascii=False) + "\n", encoding="utf-8")
        if target.exists():
            raise ContractError(f"运行目录已存在，拒绝覆盖: {target}")
        stage.rename(target)
    return target


def summarize_runs(root: Path) -> Path:
    """扫描 outputs/runs 下的全部运行并重建 outputs/run_index.csv。

    参数:
        root: 仓库根目录。
    返回:
        Path: 生成的 outputs/run_index.csv 路径。
    异常:
        ContractError: 某个运行的 run/来源/摘要 JSON 结构不符合预期。
    """
    root = root.resolve()
    # parents: 需要扫描的父目录列表；当前项目固定为 outputs/runs。
    parents = [relative_path(root, "outputs/runs")]
    # rows: 按运行汇总出的索引行；每行键对应 INDEX_COLUMNS。
    rows = []
    for parent in sorted(parents):
        # path: 每个 run.json 的路径；用其父目录定位同一运行的 provenance 与 summary。
        for path in sorted(parent.rglob("run.json")):
            # run/provenance/summary 分别是运行元数据、冻结来源和训练摘要。
            run = read_json(path)
            provenance = read_json(path.parent / "provenance.json")
            summary_path = path.parent / "summary.json"
            summary = read_json(summary_path) if summary_path.is_file() else {}
            if (not isinstance(run, dict) or not isinstance(provenance, dict)
                    or not isinstance(summary, dict) or not isinstance(summary.get("best_metrics", {}), dict)):
                raise ContractError(f"运行或汇总结构无效: {path.parent}")
            # metrics: 尚未完成运行的 summary 通常为空字典，索引中对应验证指标保持空值。
            metrics = summary.get("best_metrics", {})
            # row 先放运行身份、状态和来源字段，再补入最佳验证指标。
            row = {"experiment_id": run.get("experiment_id"), "run_id": run.get("run_id"),
                   "owner": run.get("owner"), "status": run.get("status"),
                   "config_sha256": provenance.get("config_sha256"),
                   "git_commit": provenance.get("source", {}).get("git_commit"),
                   "best_epoch": summary.get("best_epoch"),
                   "elapsed_seconds": summary.get("elapsed_seconds"),
                   "run_path": path.parent.relative_to(root).as_posix()}
            # 逐个填入四项最佳验证指标；缺失时写入空字符串。
            for key in ("val_accuracy", "val_macro_precision", "val_macro_recall", "val_macro_f1"):
                row[key] = metrics.get(key)
            rows.append(row)
    # 写临时 CSV 后原子替换索引，避免扫描/写入中断留下截断文件。
    output = root / "outputs/run_index.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                                     dir=output.parent, prefix=".index-", suffix=".csv") as stream:
        # temporary: 已打开的临时索引文件路径；写完后再替换正式 output。
        temporary = Path(stream.name)
        try:
            # DictWriter 固定字段顺序并写入表头，然后批量写入全部运行行。
            writer = csv.DictWriter(stream, fieldnames=INDEX_COLUMNS)
            writer.writeheader(); writer.writerows(rows)
        except BaseException:
            # 写失败时关闭句柄并清理临时文件，不触碰旧索引。
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, output)
    finally:
        # 原子替换成功后临时文件已不存在；异常情况下兜底清理。
        temporary.unlink(missing_ok=True)
    return output

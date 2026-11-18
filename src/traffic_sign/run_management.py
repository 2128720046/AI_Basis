"""Prepare auditable runs and summarize artifacts; this module never trains."""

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


SOURCE_PATHS = ["src", "scripts", "configs", "metadata", "tests", "pyproject.toml", "requirements.txt"]
INDEX_COLUMNS = ["experiment_id", "run_id", "owner", "status", "config_sha256", "git_commit",
                 "best_epoch", "val_accuracy", "val_macro_precision", "val_macro_recall",
                 "val_macro_f1", "elapsed_seconds", "run_path"]


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value):
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def run_lock(run_dir):
    """进程退出后由操作系统释放；避免同时执行或恢复同一个运行。"""
    with (run_dir / ".run.lock").open("a+b") as stream:
        if stream.seek(0, 2) == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ContractError("该运行仍被训练进程占用，请先结束原进程后再恢复") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def source_fingerprints(root):
    paths = [p for name in ("src", "scripts", "configs", "tests")
             for p in (root / name).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    paths += [root / name for name in ("requirements.txt", "pyproject.toml") if (root / name).is_file()]
    return {p.relative_to(root).as_posix(): file_hash(p) for p in paths}


def training_source(fingerprints):
    return {name: digest for name, digest in fingerprints.items()
            if name.startswith(("src/", "scripts/")) or name in ("requirements.txt", "pyproject.toml")}


def capture_source(root: Path, *, require_clean: bool = True) -> dict:
    def git(*args):
        try:
            result = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                                    encoding="utf-8", errors="replace", check=False)
        except OSError as exc:
            raise ContractError("运行准备要求 Git 可用") from exc
        if result.returncode:
            raise ContractError("正式运行要求 Git 仓库已有提交；请先检查并提交源码、配置和数据清单")
        return result.stdout.strip()

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain=v1", "--untracked-files=all", "--", *SOURCE_PATHS)
    if status and require_clean:
        raise ContractError("源码、配置、清单或测试存在未提交修改；请提交后再准备正式运行")
    return {"git_commit": commit, "dirty": bool(status), "source_paths": SOURCE_PATHS,
            "git_status": status.splitlines(),
            "untracked_files": [line[3:] for line in status.splitlines() if line.startswith("?? ")],
            "working_tree_diff": git("diff", "HEAD", "--", *SOURCE_PATHS) if status else "",
            "file_sha256": source_fingerprints(root)}


def capture_environment() -> dict:
    packages = {}
    for name in ("paddlepaddle", "paddlepaddle-gpu", "numpy", "Pillow", "pandas",
                 "scikit-learn", "matplotlib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"captured_at_utc": timestamp(), "python_version": sys.version,
            "python_executable": sys.executable, "platform": platform.platform(),
            "packages": packages, "gpu": None, "cuda": None, "cudnn": None,
            "device_verified": False, "memory_unit": "MiB",
            "note": "管理工具只记录可读取的包版本；训练器须补充并验证设备和GPU运行环境"}


def prepare_run(root: Path, config: dict, owner: str) -> Path:
    root = root.resolve()
    if not owner.strip() or "\n" in owner or "\r" in owner:
        raise ContractError("负责人不能为空或含换行")
    inputs = validate_inputs(root, config)
    source = capture_source(root, require_clean=False)
    experiment_id = config["experiment"]["id"]
    parent = relative_path(root, config["runtime"]["output_root"]) / config["model"]["name"]
    parent.mkdir(parents=True, exist_ok=True)
    run_id = f"{experiment_id}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    target = parent / run_id
    # Build a complete prepared directory before publishing it in the run index.
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=parent) as temporary:
        stage = Path(temporary) / "run"
        (stage / "inputs").mkdir(parents=True)
        hashes = {}
        for name, path in inputs.items():
            copyfile(path, stage / "inputs" / name)
            hashes[name] = file_hash(stage / "inputs" / name)
        snapshot_config = copy.deepcopy(config)
        for key, name in (("label_map", "label_map.json"), ("summary", "dataset_summary.json"),
                          ("train_manifest", "train.csv"), ("val_manifest", "val.csv"),
                          ("test_manifest", "test.csv")):
            snapshot_config["dataset"][key] = f"inputs/{name}"
        validate_inputs(stage, snapshot_config)
        config_digest = json_hash(config)
        write_json(stage / "config.resolved.json", config)
        write_json(stage / "provenance.json", {"schema_version": 1, "config_sha256": config_digest,
                   "input_sha256": hashes, "source": source})
        write_json(stage / "environment.json", capture_environment())
        now = timestamp()
        write_json(stage / "run.json", {"schema_version": 1, "run_id": run_id,
                   "experiment_id": experiment_id, "kind": "formal", "owner": owner.strip(), "status": "prepared",
                   "created_at_utc": now, "started_at_utc": None, "finished_at_utc": None,
                   "parent_run_id": None, "error": None})
        (stage / "events.jsonl").write_text(json.dumps({"timestamp_utc": now,
              "event": "prepared", "details": {"config_sha256": config_digest}},
              ensure_ascii=False) + "\n", encoding="utf-8")
        if target.exists():
            raise ContractError(f"运行目录已存在，拒绝覆盖: {target}")
        stage.rename(target)
    return target


def summarize_runs(root: Path) -> Path:
    root = root.resolve()
    parents = [relative_path(root, "outputs/runs")]
    rows = []
    for parent in sorted(parents):
        for path in sorted(parent.rglob("run.json")):
            run = read_json(path)
            provenance = read_json(path.parent / "provenance.json")
            summary_path = path.parent / "summary.json"
            summary = read_json(summary_path) if summary_path.is_file() else {}
            if (not isinstance(run, dict) or not isinstance(provenance, dict)
                    or not isinstance(summary, dict) or not isinstance(summary.get("best_metrics", {}), dict)):
                raise ContractError(f"运行或汇总结构无效: {path.parent}")
            metrics = summary.get("best_metrics", {})
            row = {"experiment_id": run.get("experiment_id"), "run_id": run.get("run_id"),
                   "owner": run.get("owner"), "status": run.get("status"),
                   "config_sha256": provenance.get("config_sha256"),
                   "git_commit": provenance.get("source", {}).get("git_commit"),
                   "best_epoch": summary.get("best_epoch"),
                   "elapsed_seconds": summary.get("elapsed_seconds"),
                   "run_path": path.parent.relative_to(root).as_posix()}
            for key in ("val_accuracy", "val_macro_precision", "val_macro_recall", "val_macro_f1"):
                row[key] = metrics.get(key)
            rows.append(row)
    output = root / "outputs/run_index.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                                     dir=output.parent, prefix=".index-", suffix=".csv") as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=INDEX_COLUMNS)
            writer.writeheader(); writer.writerows(rows)
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output

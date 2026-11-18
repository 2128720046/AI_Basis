"""带提交指针的完整检查点；保留最近两份，父运行永不改写。"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

import paddle

from traffic_sign.config import ContractError, read_json
from traffic_sign.run_management import file_hash, timestamp, write_json

REPLAY_STRATEGY = "per_step_seed_v1"
FILES = ("last.pdparams", "last.state.pkl", "best.pdparams")


def atomic_save(value, path):
    temporary = path.with_name(path.name + ".tmp")
    try:
        paddle.save(value, str(temporary))
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_copy(source, target):
    temporary = target.with_name(target.name + ".tmp")
    try:
        shutil.copyfile(source, temporary)
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_record(run_dir, which="current"):
    path = run_dir / "checkpoints/latest.json"
    if not path.is_file():
        raise ContractError("没有可恢复的完整检查点；旧版试跑状态不支持续训，请保留原结果并新建训练")
    pointer = read_json(path)
    record = pointer.get(which)
    if pointer.get("schema_version") != 1 or not isinstance(record, dict):
        raise ContractError("检查点指针无效或没有上一份检查点")
    name = record.get("directory", "")
    if not name.startswith("step_") or Path(name).name != name or "/" in name or "\\" in name:
        raise ContractError("检查点目录无效")
    directory = run_dir / "checkpoints" / name
    if set(record.get("sha256", {})) != set(FILES):
        raise ContractError("检查点缺少文件哈希")
    for filename, digest in record["sha256"].items():
        path = directory / filename
        if not path.is_file() or file_hash(path) != digest:
            raise ContractError(f"检查点不完整或哈希不匹配: {filename}")
    return directory, record


def load_checkpoint(run_dir, which="current", *, return_numpy=False):
    directory, record = checkpoint_record(run_dir, which)
    state = paddle.load(str(directory / "last.state.pkl"), return_numpy=return_numpy)
    if (state.get("schema_version") != 2 or not state.get("resume_supported")
            or state.get("paddle_rng", {}).get("strategy") != REPLAY_STRATEGY):
        raise ContractError("此检查点未实现当前 CPU 恢复协议")
    if state.get("model_sha256") != record["sha256"]["last.pdparams"]:
        raise ContractError("优化器状态与模型权重不匹配")
    return state, directory


def save_checkpoint(run_dir, model, optimizer, state):
    parent = run_dir / "checkpoints"
    parent.mkdir(exist_ok=True)
    pointer_path = parent / "latest.json"
    previous = read_json(pointer_path) if pointer_path.is_file() else {}
    name = f"step_{state['global_step']:08d}_{uuid4().hex[:8]}"
    target = parent / name
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        atomic_save(model.state_dict(), stage / "last.pdparams")
        best = parent / "best.pdparams"
        # 第一轮验证前还没有最佳模型，临时副本不参与选优（best_epoch=0）。
        atomic_copy(best if best.is_file() else stage / "last.pdparams", stage / "best.pdparams")
        state = dict(state, schema_version=2, optimizer=optimizer.state_dict(),
                     model_sha256=file_hash(stage / "last.pdparams"))
        atomic_save(state, stage / "last.state.pkl")
        record = {"directory": name, "saved_at_utc": timestamp(),
                  "global_step": state["global_step"], "epoch": state["epoch"],
                  "batch_in_epoch": state["batch_in_epoch"],
                  "completed_epochs": state["completed_epochs"],
                  "sha256": {n: file_hash(stage / n) for n in FILES}}
        stage.rename(target)
    # 只有三个文件均成功落盘之后才原子发布新指针。
    write_json(pointer_path, {"schema_version": 1, "current": record,
                             "previous": previous.get("current")})
    # 兼容评估和人工查看；恢复只信任上面的完整提交，不依赖这些别名的一致性。
    for filename in FILES:
        atomic_copy(target / filename, parent / filename)
    obsolete = previous.get("previous")
    if obsolete:
        stale = parent / obsolete["directory"]
        # 只清理由本模块发布过且已不在最近两份中的检查点。
        if stale.parent == parent and stale.name.startswith("step_") and stale.is_dir():
            shutil.rmtree(stale)
    return record

"""带提交指针的完整检查点；保留最近两份，父运行永不改写。"""
# 检查点采用“先写临时目录、校验哈希、再原子切换指针”的方式发布，恢复只信任 latest.json。
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

import paddle

from traffic_sign.config import ContractError, read_json
from traffic_sign.run_management import file_hash, timestamp, write_json

# REPLAY_STRATEGY: 保存的 PyTorch/Paddle 随机数回放策略版本，用于拒绝不兼容的旧检查点。
REPLAY_STRATEGY = "per_step_seed_v1"
# FILES: 每个完整检查点目录必须齐备的三个文件及哈希校验对象。
FILES = ("last.pdparams", "last.state.pkl", "best.pdparams")


def atomic_save(value, path):
    """把 Paddle 对象原子写入目标路径。

    参数:
        value: 待保存对象，例如模型 state_dict 或训练状态字典。
        path: 最终目标文件路径。
    返回:
        None。写入成功时目标路径替换为新内容，失败时清理临时文件。
    """
    # temporary: 与目标同目录的临时文件，保证 os.replace 在同一文件系统内原子完成。
    temporary = path.with_name(path.name + ".tmp")
    try:
        paddle.save(value, str(temporary))
        # 强制把临时文件内容刷到磁盘后再替换，降低掉电或进程中断留下半截文件的风险。
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        # 成功时临时文件已被替换；失败时尽量清理残留临时文件。
        temporary.unlink(missing_ok=True)


def atomic_copy(source, target):
    """原子复制文件到目标路径。

    参数:
        source: 源文件路径。
        target: 最终目标文件路径。
    返回:
        None。先复制到临时文件并刷盘，再原子替换目标。
    """
    # temporary: 与目标同目录的临时副本；复制完成前目标旧文件保持不变。
    temporary = target.with_name(target.name + ".tmp")
    try:
        shutil.copyfile(source, temporary)
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        # 无论成功或异常都确保不会遗留 .tmp 文件。
        temporary.unlink(missing_ok=True)


def checkpoint_record(run_dir, which="current"):
    """读取并校验 latest.json 指向的某份检查点目录。

    参数:
        run_dir: 当前运行目录。
        which: 选择 "current"（最近一次提交）或 "previous"（上一份提交）。
    返回:
        tuple[Path, dict]: 校验通过的检查点目录和对应的指针记录。
    异常:
        ContractError: 指针不存在、结构无效、目录名不安全或文件哈希不匹配时抛出。
    """
    # path: latest.json 指针文件；没有指针说明不存在可恢复的完整检查点。
    path = run_dir / "checkpoints/latest.json"
    if not path.is_file():
        raise ContractError("没有可恢复的完整检查点；旧版试跑状态不支持续训，请保留原结果并新建训练")
    # pointer: latest.json 的完整内容，包含 schema_version 以及 current/previous 两个槽位。
    pointer = read_json(path)
    # record: 本次要读取的槽位记录；需为字典且 schema_version 为 1。
    record = pointer.get(which)
    if pointer.get("schema_version") != 1 or not isinstance(record, dict):
        raise ContractError("检查点指针无效或没有上一份检查点")
    # name: 检查点目录名；必须形如 step_* 且不能含路径分隔符，防止路径穿越。
    name = record.get("directory", "")
    if not name.startswith("step_") or Path(name).name != name or "/" in name or "\\" in name:
        raise ContractError("检查点目录无效")
    # directory: 实际检查点目录，必须与指针记录中的目录名一致。
    directory = run_dir / "checkpoints" / name
    # sha256 字典必须恰好覆盖 FILES 中的三个文件，缺失或多出都视为损坏。
    if set(record.get("sha256", {})) != set(FILES):
        raise ContractError("检查点缺少文件哈希")
    # filename: 待校验文件名；digest: 指针中记录的 SHA-256 摘要。
    for filename, digest in record["sha256"].items():
        path = directory / filename
        if not path.is_file() or file_hash(path) != digest:
            raise ContractError(f"检查点不完整或哈希不匹配: {filename}")
    # 所有文件均存在且内容哈希与提交时一致，可用于恢复。
    return directory, record


def load_checkpoint(run_dir, which="current", *, return_numpy=False):
    """加载检查点状态并校验其恢复协议和模型摘要。

    参数:
        run_dir: 当前运行目录。
        which: 选择 "current" 或 "previous" 检查点。
        return_numpy: 是否让 Paddle 以 NumPy 对象返回 Tensor，避免恢复阶段额外创建调度 Tensor。
    返回:
        tuple[dict, Path]: 反序列化后的训练状态字典和检查点目录。
    异常:
        ContractError: 状态版本、恢复能力、随机数策略或模型权重哈希不匹配时抛出。
    """
    # directory: 已通过文件完整性校验的检查点目录；record: 指针记录。
    directory, record = checkpoint_record(run_dir, which)
    # state: 训练状态字典，包含轮次、步数、指标历史、随机数状态及优化器状态等。
    state = paddle.load(str(directory / "last.state.pkl"), return_numpy=return_numpy)
    if (state.get("schema_version") != 2 or not state.get("resume_supported")
            or state.get("paddle_rng", {}).get("strategy") != REPLAY_STRATEGY):
        raise ContractError("此检查点未实现当前 CPU 恢复协议")
    # 状态字典记录的模型文件摘要必须等于本次提交的 last.pdparams 摘要，确保状态与权重配套。
    if state.get("model_sha256") != record["sha256"]["last.pdparams"]:
        raise ContractError("优化器状态与模型权重不匹配")
    return state, directory


def save_checkpoint(run_dir, model, optimizer, state):
    """保存一份完整检查点，并保留当前和上一份共两个可恢复版本。

    参数:
        run_dir: 当前运行目录，检查点写入其 checkpoints 子目录。
        model: 正在训练的 Paddle 模型，用于导出参数字典。
        optimizer: 正在使用的优化器，用于导出动量/二阶矩等状态。
        state: 调用方汇总的训练状态字典（轮次、步数、历史、随机数等）。
    返回:
        dict: 本次新检查点的指针记录（目录、步数、轮次、完成轮数和文件哈希）。
    """
    # parent: 检查点根目录；pointer_path: 原子提交指针文件路径。
    parent = run_dir / "checkpoints"
    parent.mkdir(exist_ok=True)
    pointer_path = parent / "latest.json"
    # previous: 保存前的指针内容；首次保存时为空字典，用于保留上一份并清理更旧版本。
    previous = read_json(pointer_path) if pointer_path.is_file() else {}
    # name: 以全局步数和随机后缀组成的唯一检查点目录名，避免并发或重试时重名。
    name = f"step_{state['global_step']:08d}_{uuid4().hex[:8]}"
    # target: 最终目录；先在临时目录中构建完整三件套，成功后再整体改名为它。
    target = parent / name
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=parent) as temp:
        # stage: 临时构建目录；在改名发布前，外部看不到不完整检查点。
        stage = Path(temp) / "bundle"
        stage.mkdir()
        # last.pdparams: 当前全局步对应的模型权重。
        atomic_save(model.state_dict(), stage / "last.pdparams")
        # best: 训练目录中已有的最佳验证权重，可能尚未产生（第一轮验证前）。
        best = parent / "best.pdparams"
        # 第一轮验证前还没有最佳模型，临时副本不参与选优（best_epoch=0）。
        atomic_copy(best if best.is_file() else stage / "last.pdparams", stage / "best.pdparams")
        # 将优化器状态和模型权重摘要写入状态字典，形成可校验的完整断点包。
        state = dict(state, schema_version=2, optimizer=optimizer.state_dict(),
                     model_sha256=file_hash(stage / "last.pdparams"))
        atomic_save(state, stage / "last.state.pkl")
        # record: 指针记录，保存目录名、阶段标识以及三个文件的 SHA-256。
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
    # filename: 需要同步到 checkpoints 根目录的兼容别名文件名。
    for filename in FILES:
        atomic_copy(target / filename, parent / filename)
    # obsolete: 保存前 pointer.previous 指向的版本；新提交后它已被当前和 previous 挤出。
    obsolete = previous.get("previous")
    if obsolete:
        # stale: 可清理的旧目录；只处理本模块生成且位于 parent 下的 step_* 目录。
        stale = parent / obsolete["directory"]
        # 只清理由本模块发布过且已不在最近两份中的检查点。
        if stale.parent == parent and stale.name.startswith("step_") and stale.is_dir():
            shutil.rmtree(stale)
    return record

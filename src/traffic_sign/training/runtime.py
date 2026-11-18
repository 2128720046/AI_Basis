"""训练状态、事件和 CPU 断点续训。"""
from __future__ import annotations
import copy
import json
from datetime import datetime, timezone
from shutil import copyfile
from uuid import uuid4
from traffic_sign.config import ContractError, json_hash, read_json, validate_config, SCHEMA
from traffic_sign.run_management import (capture_environment, file_hash, run_lock,
    source_fingerprints, timestamp, training_source, write_json)


def event(run_dir, name, details):
    with (run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"timestamp_utc": timestamp(), "event": name, "details": details},
                               ensure_ascii=False, allow_nan=False) + "\n")


def update_status(run_dir, status, error=None):
    run = read_json(run_dir / "run.json")
    run["status"], run["error"] = status, error
    if status == "running":
        run["started_at_utc"] = timestamp()
    else:
        run["finished_at_utc"] = timestamp()
    write_json(run_dir / "run.json", run)
    event(run_dir, status, {"error": error})


def prepare_resume(root, parent, owner, expected_model=None, which="current"):
    """从原始快照及已提交断点建立子运行；不依赖后来修改的 metadata。"""
    from traffic_sign.training.checkpoints import checkpoint_record, load_checkpoint
    parent = (root / parent).resolve()
    if not parent.is_relative_to((root / "outputs").resolve()) or not (parent / "run.json").is_file():
        raise ContractError("恢复路径必须是本仓库 outputs 下的完整运行目录")
    with run_lock(parent):
        previous_run = read_json(parent / "run.json")
        if previous_run["status"] not in ("failed", "interrupted", "running"):
            raise ContractError("只能恢复中断或失败的运行；已完成运行不能重复续训")
        config = read_json(parent / "config.resolved.json")
        provenance = read_json(parent / "provenance.json")
        if json_hash(config) != provenance["config_sha256"]:
            raise ContractError("父运行配置哈希不匹配")
        validate_config(config, SCHEMA, root)
        if expected_model and config["model"]["name"] != expected_model:
            raise ContractError(f"此入口仅用于 {expected_model}")
        if config["runtime"]["device"] != "cpu" or config["training"]["num_workers"] != 0:
            raise ContractError("当前断点恢复仅支持 CPU、workers=0")
        for name, digest in provenance["input_sha256"].items():
            if file_hash(parent / "inputs" / name) != digest:
                raise ContractError(f"父运行输入快照哈希不匹配: {name}")
        expected_source = provenance["source"].get("file_sha256")
        if expected_source is None or training_source(source_fingerprints(root)) != training_source(expected_source):
            raise ContractError("训练源码或依赖发生变化，拒绝以不同代码恢复原实验")
        # 首次创建 Paddle Tensor 前落实线程数，避免恢复加载先初始化成另一套线程池。
        import paddle
        paddle.set_device("cpu")
        paddle.set_flags({"FLAGS_paddle_num_threads": config["runtime"]["cpu_threads"]})
        # 准备阶段只核验元信息；在模型构建完成后才恢复 Tensor 状态。
        state, checkpoint_dir = load_checkpoint(parent, which, return_numpy=True)
        if state["config_sha256"] != provenance["config_sha256"] or state["input_sha256"] != provenance["input_sha256"]:
            raise ContractError("检查点与父运行配置/输入快照不匹配")
        if state["completed_epochs"] > config["training"]["epochs"]:
            raise ContractError("检查点轮次超过配置预算")
        _, record = checkpoint_record(parent, which)
        run_id = f"{config['experiment']['id']}_RESUME_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
        run_dir = parent.parent / run_id
        (run_dir / "inputs").mkdir(parents=True, exist_ok=False)
        for name in provenance["input_sha256"]:
            copyfile(parent / "inputs" / name, run_dir / "inputs" / name)
        copyfile(parent / "config.resolved.json", run_dir / "config.resolved.json")
        # 子运行拥有完整断点副本，准备后不再依赖父目录权重是否可访问。
        target_checkpoint = run_dir / "checkpoints" / record["directory"]
        target_checkpoint.mkdir(parents=True)
        for name in record["sha256"]:
            copyfile(checkpoint_dir / name, target_checkpoint / name)
            if file_hash(target_checkpoint / name) != record["sha256"][name]:
                raise ContractError("恢复断点副本校验失败")
            copyfile(checkpoint_dir / name, run_dir / "checkpoints" / name)
        write_json(run_dir / "checkpoints/latest.json", {"schema_version": 1, "current": record, "previous": None})
        provenance = copy.deepcopy(provenance)
        provenance["resume"] = {"parent_run_id": parent.name, "parent_run_path": parent.relative_to(root).as_posix(),
            "checkpoint": record, "checkpoint_choice": which, "parent_observed_status": previous_run["status"],
            "current_source_file_sha256": source_fingerprints(root)}
        write_json(run_dir / "provenance.json", provenance)
        write_json(run_dir / "environment.json", capture_environment())
        write_json(run_dir / "run.json", {"schema_version": 1, "run_id": run_id,
            "experiment_id": config["experiment"]["id"], "kind": previous_run.get("kind", "formal"),
            "owner": owner, "status": "prepared", "created_at_utc": timestamp(),
            "started_at_utc": None, "finished_at_utc": None, "parent_run_id": parent.name, "error": None})
        event(run_dir, "prepared", {"parent_run_id": parent.name})
        event(run_dir, "resume", provenance["resume"])
    return config, run_dir

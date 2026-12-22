"""训练状态、事件和 CPU 断点续训。"""
# 本模块只管理运行元数据与恢复目录准备，不执行模型前向/反向计算。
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
    """向运行事件日志追加一条 JSON Lines 记录。

    参数:
        run_dir: 当前运行目录。
        name: 事件名称，例如 "prepared"、"resume"、"running"。
        details: 事件附带的结构化详情字典。
    返回:
        None。每次调用向 events.jsonl 追加一行，失败不会覆盖旧事件。
    """
    # 以追加模式打开事件文件，保留同一运行的全部事件顺序。
    with (run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
        # timestamp_utc 记录 UTC 时间；ensure_ascii=False 保留中文，allow_nan=False 拒绝非法数值。
        stream.write(json.dumps({"timestamp_utc": timestamp(), "event": name, "details": details},
                               ensure_ascii=False, allow_nan=False) + "\n")


def update_status(run_dir, status, error=None):
    """更新 run.json 中的运行状态、错误信息及对应的开始/结束时间。

    参数:
        run_dir: 当前运行目录。
        status: 新状态，如 "prepared"、"running"、"completed"、"failed" 或 "interrupted"。
        error: 可选错误文本；仅失败或中断时通常非空。
    返回:
        None。同时向 events.jsonl 写入一次状态事件。
    """
    # run: 现有运行元数据；在保留 run_id、owner 等字段的基础上原地更新状态。
    run = read_json(run_dir / "run.json")
    run["status"], run["error"] = status, error
    if status == "running":
        # 首次进入运行态时记录开始时间。
        run["started_at_utc"] = timestamp()
    else:
        # 结束态（completed/failed/interrupted）记录结束时间。
        run["finished_at_utc"] = timestamp()
    write_json(run_dir / "run.json", run)
    # 同步事件流，便于从 events.jsonl 还原状态变化时间线。
    event(run_dir, status, {"error": error})


def prepare_resume(root, parent, owner, expected_model=None, which="current"):
    """从原始快照及已提交断点建立子运行；不依赖后来修改的 metadata。"""
    # 延迟导入检查点模块，避免模块加载阶段建立不必要的循环依赖。
    from traffic_sign.training.checkpoints import checkpoint_record, load_checkpoint
    # parent: 父运行绝对路径；必须在仓库 outputs 目录内，且存在 run.json。
    parent = (root / parent).resolve()
    if not parent.is_relative_to((root / "outputs").resolve()) or not (parent / "run.json").is_file():
        raise ContractError("恢复路径必须是本仓库 outputs 下的完整运行目录")
    # 对父目录加运行锁，避免其他进程同时修改父运行状态或清理检查点。
    with run_lock(parent):
        # previous_run: 父运行元数据，用于确认是否允许恢复及继承 kind。
        previous_run = read_json(parent / "run.json")
        if previous_run["status"] not in ("failed", "interrupted", "running"):
            raise ContractError("只能恢复中断或失败的运行；已完成运行不能重复续训")
        # config: 父运行实际生效的完整配置；provenance: 父运行配置、输入和源码的哈希快照。
        config = read_json(parent / "config.resolved.json")
        provenance = read_json(parent / "provenance.json")
        if json_hash(config) != provenance["config_sha256"]:
            raise ContractError("父运行配置哈希不匹配")
        validate_config(config, SCHEMA, root)
        # 若入口固定了模型（例如 scripts/resnet/train.py），父运行也必须属于该模型。
        if expected_model and config["model"]["name"] != expected_model:
            raise ContractError(f"此入口仅用于 {expected_model}")
        # 当前只允许确定性 CPU、单进程恢复，避免多 worker 导致随机顺序不可重放。
        if config["runtime"]["device"] != "cpu" or config["training"]["num_workers"] != 0:
            raise ContractError("当前断点恢复仅支持 CPU、workers=0")
        # 逐项核对父运行 inputs 下的固定输入快照，防止数据在中断期间被替换。
        # name: 快照文件名；digest: 父运行记录的文件 SHA-256。
        for name, digest in provenance["input_sha256"].items():
            if file_hash(parent / "inputs" / name) != digest:
                raise ContractError(f"父运行输入快照哈希不匹配: {name}")
        # expected_source: 父运行记录的源码与依赖文件哈希；实际源码必须与其一致。
        expected_source = provenance["source"].get("file_sha256")
        if expected_source is None or training_source(source_fingerprints(root)) != training_source(expected_source):
            raise ContractError("训练源码或依赖发生变化，拒绝以不同代码恢复原实验")
        # 首次创建 Paddle Tensor 前落实线程数，避免恢复加载先初始化成另一套线程池。
        import paddle
        paddle.set_device("cpu")
        paddle.set_flags({"FLAGS_paddle_num_threads": config["runtime"]["cpu_threads"]})
        # 准备阶段只核验元信息；在模型构建完成后才恢复 Tensor 状态。
        # state: 已提交断点的训练状态（轮次、步数、优化器和随机数状态）；
        # checkpoint_dir: 同时通过完整性校验的检查点目录。
        state, checkpoint_dir = load_checkpoint(parent, which, return_numpy=True)
        if state["config_sha256"] != provenance["config_sha256"] or state["input_sha256"] != provenance["input_sha256"]:
            raise ContractError("检查点与父运行配置/输入快照不匹配")
        if state["completed_epochs"] > config["training"]["epochs"]:
            raise ContractError("检查点轮次超过配置预算")
        # record: 检查点指针记录，包含目录名和各文件摘要，用于在子运行中复制校验。
        _, record = checkpoint_record(parent, which)
        # run_id: 子运行唯一标识，包含父实验 ID、RESUME 标记、UTC 时间和随机后缀。
        run_id = f"{config['experiment']['id']}_RESUME_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
        # run_dir: 与父运行同级的独立子运行目录；父目录保持只读、不改写。
        run_dir = parent.parent / run_id
        (run_dir / "inputs").mkdir(parents=True, exist_ok=False)
        # 完整复制输入快照和冻结配置，后续子运行不再引用父目录中的可变文件。
        for name in provenance["input_sha256"]:
            copyfile(parent / "inputs" / name, run_dir / "inputs" / name)
        copyfile(parent / "config.resolved.json", run_dir / "config.resolved.json")
        # 子运行拥有完整断点副本，准备后不再依赖父目录权重是否可访问。
        # target_checkpoint: 子运行中的检查点副本目录；checkpoint_dir 为父运行源目录。
        target_checkpoint = run_dir / "checkpoints" / record["directory"]
        target_checkpoint.mkdir(parents=True)
        # name: 三件套文件名；逐个复制后立即用父记录摘要校验，防止半复制。
        for name in record["sha256"]:
            copyfile(checkpoint_dir / name, target_checkpoint / name)
            if file_hash(target_checkpoint / name) != record["sha256"][name]:
                raise ContractError("恢复断点副本校验失败")
            copyfile(checkpoint_dir / name, run_dir / "checkpoints" / name)
        # 子运行最新指针只指向刚复制的 current，previous 置空，避免指向不存在的旧版本。
        write_json(run_dir / "checkpoints/latest.json", {"schema_version": 1, "current": record, "previous": None})
        # 深拷贝 provenance，避免修改父记录对象；resume 字段写入父运行、断点位置和源码指纹。
        provenance = copy.deepcopy(provenance)
        provenance["resume"] = {"parent_run_id": parent.name, "parent_run_path": parent.relative_to(root).as_posix(),
            "checkpoint": record, "checkpoint_choice": which, "parent_observed_status": previous_run["status"],
            "current_source_file_sha256": source_fingerprints(root)}
        write_json(run_dir / "provenance.json", provenance)
        write_json(run_dir / "environment.json", capture_environment())
        # run.json 初始状态为 prepared；真正开始训练时再由 update_status 切到 running。
        write_json(run_dir / "run.json", {"schema_version": 1, "run_id": run_id,
            "experiment_id": config["experiment"]["id"], "kind": previous_run.get("kind", "formal"),
            "owner": owner, "status": "prepared", "created_at_utc": timestamp(),
            "started_at_utc": None, "finished_at_utc": None, "parent_run_id": parent.name, "error": None})
        # 事件流记录准备完成及恢复来源，便于审计整个续训链。
        event(run_dir, "prepared", {"parent_run_id": parent.name})
        event(run_dir, "resume", provenance["resume"])
    return config, run_dir

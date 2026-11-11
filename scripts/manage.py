"""Repository management entry point. Run from any working directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_sign.config import ContractError, load_config, validate_matrix
from traffic_sign.run_management import prepare_run, summarize_runs


def main() -> int:
    parser = argparse.ArgumentParser(description="交通标志课设配置与运行管理；不执行训练")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="检查全部实验配置和差异")
    show = commands.add_parser("show", help="展示合并后的完整配置")
    show.add_argument("--experiment", required=True)
    prepare = commands.add_parser("prepare", help="检查数据与源码并保存 prepared 运行快照")
    prepare.add_argument("--experiment", required=True)
    prepare.add_argument("--owner", required=True)
    commands.add_parser("summarize", help="生成本地运行索引，不验收训练成果")
    args = parser.parse_args()
    try:
        if args.command == "validate":
            configs = validate_matrix(ROOT)
            print(f"配置检查通过：{len(configs)} 组，含 2 组基线与至少 10 组设置调整。")
            print("此检查不代表数据、依赖、GPU 或训练已验证。")
        elif args.command == "show":
            config = load_config(ROOT, args.experiment)
            print(json.dumps(config, ensure_ascii=False, indent=2))
        elif args.command == "prepare":
            path = prepare_run(ROOT, args.experiment, args.owner)
            print(f"已保存准备记录：{path}")
            print("状态 prepared；尚未启动训练。")
        elif args.command == "summarize":
            print(f"已生成本地运行索引：{summarize_runs(ROOT)}")
        return 0
    except (ContractError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

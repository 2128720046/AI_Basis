"""Repository management entry point. Run from any working directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_sign.config import ContractError, load_config
from traffic_sign.run_management import summarize_runs


def main() -> int:
    parser = argparse.ArgumentParser(description="交通标志课设配置与运行管理；不执行训练")
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("show", help="展示模型合并后的完整训练配置")
    show.add_argument("--model", required=True, choices=("resnet18", "vgg11"))
    show.add_argument("--config", default=None)
    commands.add_parser("summarize", help="生成本地运行索引，不验收训练成果")
    args = parser.parse_args()
    try:
        if args.command == "show":
            print(json.dumps(load_config(ROOT, args.model, args.config), ensure_ascii=False, indent=2))
        else:
            print(f"已生成本地运行索引：{summarize_runs(ROOT)}")
        return 0
    except (ContractError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

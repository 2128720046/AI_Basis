"""Repository management entry point. Run from any working directory."""
# 管理命令行只负责查看配置和汇总运行索引，不会启动训练。

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# ROOT: 仓库根目录；把 src 加入导入路径后可支持从任意当前目录运行脚本。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_sign.config import ContractError, load_config
from traffic_sign.run_management import summarize_runs


def main() -> int:
    """解析 show/summarize 子命令并执行对应管理操作。

    返回:
        int: 0 表示成功；2 表示配置或文件系统契约错误。
    """
    # parser 是主解析器；commands 下挂 show 与 summarize 两个子命令。
    parser = argparse.ArgumentParser(description="交通标志课设配置与运行管理；不执行训练")
    commands = parser.add_subparsers(dest="command", required=True)
    # show 子命令输出合并后的完整配置，可选择模型专属覆盖文件。
    show = commands.add_parser("show", help="展示模型合并后的完整训练配置")
    show.add_argument("--model", required=True, choices=("resnet18", "vgg11"))
    show.add_argument("--config", default=None)
    commands.add_parser("summarize", help="生成本地运行索引，不验收训练成果")
    # args: 解析后的参数对象；args.command 决定执行分支。
    args = parser.parse_args()
    try:
        if args.command == "show":
            # 读取并验证配置后以可读 JSON 输出，不修改任何文件。
            print(json.dumps(load_config(ROOT, args.model, args.config), ensure_ascii=False, indent=2))
        else:
            # 重建 outputs/run_index.csv，并把生成路径反馈给用户。
            print(f"已生成本地运行索引：{summarize_runs(ROOT)}")
        return 0
    except (ContractError, OSError) as exc:
        # 预期内的配置/文件错误只打印简短错误并以非零状态退出。
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

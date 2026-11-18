"""resnet18 独立启动入口，复用公共 Paddle 训练器。"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from traffic_sign.training.train import main

if __name__ == "__main__":
    # 从任意目录启动时仍以仓库为根；显式 --root 可以覆盖。
    if "--root" not in sys.argv:
        sys.argv.extend(["--root", str(ROOT)])
    main(expected_model="resnet18")

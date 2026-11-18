"""在导入 Paddle/NumPy 前按实际运行配置设置 CPU 原生线程池。"""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys


def configure_cpu_environment(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)

    def option(name):
        for index, value in enumerate(argv):
            if value == name and index + 1 < len(argv):
                return argv[index + 1]
            if value.startswith(name + "="):
                return value.split("=", 1)[1]
        return None

    root = Path(option("--root") or Path(__file__).resolve().parents[3]).resolve()
    runtime = json.loads((root / "configs/base.json").read_text(encoding="utf-8"))["runtime"]
    resume = option("--resume")
    if resume:
        runtime = json.loads((root / resume / "config.resolved.json").read_text(encoding="utf-8"))["runtime"]
    elif override := option("--config"):
        patch = json.loads((root / override).read_text(encoding="utf-8"))
        if isinstance(patch, dict) and isinstance(patch.get("runtime"), dict):
            runtime = {**runtime, **patch["runtime"]}
    threads = runtime.get("cpu_threads", 8)
    if runtime.get("device") == "cpu" and type(threads) is int and threads > 0:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "FLAGS_paddle_num_threads"):
            os.environ[name] = str(threads)
        os.environ["OMP_DYNAMIC"] = "FALSE"
        return threads
    return None

"""在导入 Paddle/NumPy 前按实际运行配置设置 CPU 原生线程池。"""
# 必须在导入 Paddle/NumPy 之前调用，否则原生库已按默认线程数完成初始化。
from __future__ import annotations
import json
import os
from pathlib import Path
import sys


def configure_cpu_environment(argv=None):
    """按实际运行配置设置 CPU 原生线程池环境变量。

    参数:
        argv: 命令行参数列表；为 None 时使用 sys.argv[1:]。
            支持 --root、--resume、--config 的 ``--name value`` 与 ``--name=value`` 写法。
    返回:
        int | None: CPU 模式下配置成功的正整数线程数；否则返回 None。
    """
    # 复制参数列表，避免修改调用方的 argv，并方便后续统一遍历。
    argv = list(sys.argv[1:] if argv is None else argv)

    def option(name):
        """从 argv 中读取指定选项的值。

        参数:
            name: 选项名，例如 "--root"。
        返回:
            str | None: 找到时返回选项值，否则返回 None。
        """
        # index: 当前参数下标；value: 当前参数文本。
        for index, value in enumerate(argv):
            if value == name and index + 1 < len(argv):
                return argv[index + 1]
            if value.startswith(name + "="):
                return value.split("=", 1)[1]
        return None

    # root: 项目根目录；优先使用 --root，否则取本文件向上三级目录并转成绝对路径。
    root = Path(option("--root") or Path(__file__).resolve().parents[3]).resolve()
    # runtime: 基础配置中的 runtime 段，作为查找线程数和设备类型的默认来源。
    runtime = json.loads((root / "configs/base.json").read_text(encoding="utf-8"))["runtime"]
    # resume: 续训时父运行目录相对 root 的路径；有值时以父运行冻结配置为准。
    resume = option("--resume")
    if resume:
        # 续训必须沿用父运行实际生效的 runtime，防止基础配置变化导致线程数漂移。
        runtime = json.loads((root / resume / "config.resolved.json").read_text(encoding="utf-8"))["runtime"]
    elif override := option("--config"):
        # patch: --config 覆盖文件内容；仅当其中含 runtime 字典时与基础 runtime 合并。
        patch = json.loads((root / override).read_text(encoding="utf-8"))
        if isinstance(patch, dict) and isinstance(patch.get("runtime"), dict):
            runtime = {**runtime, **patch["runtime"]}
    # threads: CPU 线程数，缺省 8；必须是严格 int 且大于 0 才可写入环境变量。
    threads = runtime.get("cpu_threads", 8)
    if runtime.get("device") == "cpu" and type(threads) is int and threads > 0:
        # 同时约束 OpenMP、MKL、OpenBLAS 与 Paddle 自身线程池，避免各库线程数不一致。
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "FLAGS_paddle_num_threads"):
            os.environ[name] = str(threads)
        # 禁止 OpenMP 根据负载动态扩缩线程，保证并发形态稳定、结果可复现。
        os.environ["OMP_DYNAMIC"] = "FALSE"
        return threads
    # 非 CPU 模式或线程数无效时不设置环境变量，交由调用方按配置处理设备。
    return None

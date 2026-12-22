"""本地单图预测 Web 面板：FastAPI 同源托管原生页面，只读已完成运行。

启动（仓库根目录）：
    python apps/web/app.py                                    # 默认登记两种模型最新的 best.pdparams
    python apps/web/app.py --run outputs/runs/vgg11/<run_id>  # 显式登记，可重复传入
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import logging
import math
import sys
import threading
from pathlib import Path, PurePosixPath

# ROOT: 仓库根目录；将 src 加入模块路径后可直接复用训练/推理包。
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from traffic_sign.config import ContractError, read_json
from traffic_sign.inference import RunArtifacts, inspect_run, load_run, predict_image

# STATIC_DIR: 前端 index.html、JavaScript 和样式表所在目录。
STATIC_DIR = Path(__file__).resolve().parent / "static"
# TEST_MANIFEST: 测试集清单，仅用于按上传文件名提供可选的“标准答案对照”，不参与推理。
TEST_MANIFEST = ROOT / "metadata/splits/test.csv"
# SUPPORTED_MODELS: 自动发现运行和模型登记支持的两套网络。
SUPPORTED_MODELS = ("resnet18", "vgg11")
# ACCEPT: 前端文件选择器接受的 MIME 类型；服务端仍会按真实文件内容再次校验。
ACCEPT = ("image/png", "image/jpeg")
# ALLOWED_FORMATS: PIL 解码后允许的真实图像格式（大写），防止伪造扩展名。
ALLOWED_FORMATS = {"PNG", "JPEG"}
# MAX_BYTES: 单张上传图片大小上限，10 MiB（10 * 1024 * 1024 字节）。
MAX_BYTES = 10 * 1024 * 1024
# LOGGER: Web 服务日志器；推理/加载失败及标签清单问题的记录入口。
LOGGER = logging.getLogger("traffic_sign.web")


class ApiError(Exception):
    """携带 HTTP 状态码和机器可读错误码的业务异常。"""

    def __init__(self, status_code: int, code: str, message: str):
        """初始化 API 错误对象。

        参数:
            status_code: 返回给浏览器的 HTTP 状态码，如 400、413、503。
            code: 前端用于分支判断的简短错误码，如 "invalid_image"。
            message: 面向用户展示的中文错误说明。
        """
        super().__init__(message)
        # 保存三个字段，供统一异常处理器构造 JSON 响应。
        self.status_code = status_code
        self.code = code
        self.message = message


def error_response(status_code: int, code: str, message: str) -> JSONResponse:
    """生成统一结构的错误 JSON 响应。

    参数:
        status_code: HTTP 状态码。
        code: 机器可读错误码。
        message: 中文错误说明。
    返回:
        JSONResponse: 内容为 {"error": {"code": ..., "message": ...}} 的响应。
    """
    return JSONResponse(status_code=status_code, content={"error": {"code": code, "message": message}})


class RunRegistry:
    """把启动参数登记为不可变 run_id 白名单，并复用已加载的模型实例。"""

    def __init__(self, run_dirs, runs_root, *, loader=load_run, predictor=predict_image):
        """初始化运行白名单和模型缓存容器。

        参数:
            run_dirs: 待登记的运行目录路径序列；相对路径按当前工作目录解析。
            runs_root: 允许登记的 outputs/runs 根目录，用于路径边界校验。
            loader: 模型加载函数，默认 load_run；测试可注入替身。
            predictor: 单图推理函数，默认 predict_image；测试可注入替身。
        """
        # runs_root: 解析后的运行根目录；loader/predictor: 可测试替换的加载与推理函数。
        self.runs_root = Path(runs_root).resolve()
        self.loader = loader
        self.predictor = predictor
        # _lock: 串行化模型首次加载和预测，避免大权重被并发重复载入。
        self._lock = threading.Lock()
        # _artifacts: run_id -> 运行元数据（模型名、类别名、最佳轮次、指标）。
        self._artifacts: dict[str, RunArtifacts] = {}
        # _checkpoints: run_id -> 已加载的模型/推理上下文缓存。
        self._checkpoints: dict[str, object] = {}
        # _order: 登记顺序；首个运行作为默认 run_id，并保持前端下拉顺序稳定。
        self._order: list[str] = []
        # raw: 构造参数中的原始运行目录；path: 解析为绝对路径后的目录。
        for raw in run_dirs:
            path = Path(raw)
            path = (path if path.is_absolute() else Path.cwd() / path).resolve()
            self._register(path)
        if not self._order:
            raise ContractError("至少需要登记一个已完成运行")
        # default_run_id: 前端未显式选择时使用的第一个运行。
        self.default_run_id = self._order[0]

    def _register(self, path: Path):
        """校验并登记一个已完成运行目录。

        参数:
            path: 解析后的绝对运行目录，必须满足 outputs/runs/<model>/<run_id>。
        异常:
            ContractError: 路径越界、模型名不符或 run_id 重复时抛出。
        """
        # 父目录的父目录必须正好是 runs_root，确保不能登记仓库外的任意目录。
        if path.parent.parent != self.runs_root:
            raise ContractError(f"运行目录必须位于 outputs/runs/<model>/<run_id>: {path}")
        # artifacts: inspect_run 校验后得到的运行产物与元信息。
        artifacts = inspect_run(path)
        if artifacts.model_name != path.parent.name:
            raise ContractError("运行目录的模型名与配置快照不一致")
        if artifacts.run_id in self._artifacts:
            raise ContractError(f"运行重复登记: {artifacts.run_id}")
        # 加入白名单和顺序列表；后续请求只能使用这里出现过的 run_id。
        self._artifacts[artifacts.run_id] = artifacts
        self._order.append(artifacts.run_id)

    def contains(self, run_id: str) -> bool:
        """判断 run_id 是否已登记在启动白名单中。"""
        return run_id in self._artifacts

    @property
    def run_ids(self) -> tuple[str, ...]:
        """按登记顺序返回全部 run_id，供启动日志和测试读取。"""
        return tuple(self._order)

    def info(self, run_id: str) -> RunArtifacts:
        """返回指定 run_id 的静态运行元数据；调用方需确保 run_id 已登记。"""
        return self._artifacts[run_id]

    def bootstrap(self, max_bytes: int) -> dict:
        """组装前端初始化所需的模型列表和上传限制。

        参数:
            max_bytes: 服务端允许的最大上传字节数，原样下发给前端做提前校验。
        返回:
            dict: models 列表（每个运行的元数据）及 upload 配置对象。
        """
        # models: 按登记顺序提取每个运行对前端展示有用的字段。
        models = [{"run_id": run_id,
                   "model_name": self._artifacts[run_id].model_name,
                   "best_epoch": self._artifacts[run_id].best_epoch,
                   "val_accuracy": self._artifacts[run_id].val_accuracy,
                   "val_macro_f1": self._artifacts[run_id].val_macro_f1}
                  for run_id in self._order]
        return {"models": models,
                "upload": {"accept": list(ACCEPT), "max_bytes": max_bytes}}

    def predict(self, run_id: str, image: Image.Image) -> dict:
        """对一张已解码的 RGB 图片执行指定运行的推理。

        参数:
            run_id: 请求指定的已登记运行 ID。
            image: PIL RGB 图像对象。
        返回:
            dict: predictor 返回的预测结果（类别 ID、类别名、置信度等）。
        异常:
            ApiError: run_id 未知返回 400；加载或推理失败返回 503。
        """
        if run_id not in self._artifacts:
            raise ApiError(400, "unknown_run", "未登记的运行，请使用启动参数登记该运行")
        # 单机单用户按串行推理设计；锁同时保护首次加载，避免重复加载大权重。
        with self._lock:
            # checkpoint: 缓存中的模型上下文；首次请求时调用注入的 loader 懒加载。
            checkpoint = self._checkpoints.get(run_id)
            if checkpoint is None:
                try:
                    checkpoint = self.loader(self._artifacts[run_id].run_dir)
                except Exception as exc:
                    LOGGER.exception("加载运行失败: %s", run_id)
                    raise ApiError(503, "inference_unavailable",
                                   "模型暂时不可用，请检查运行权重和推理环境") from exc
                # 加载成功后缓存，后续同运行请求直接复用。
                self._checkpoints[run_id] = checkpoint
            try:
                # 在锁内调用 predictor，保证同一时刻只有一个预测占用模型。
                return self.predictor(image, checkpoint)
            except Exception as exc:
                LOGGER.exception("运行推理失败: %s", run_id)
                raise ApiError(503, "inference_unavailable",
                               "推理暂时不可用，请稍后重试") from exc


def upload_filename(value: str | None) -> str:
    """只取文件名，兼容浏览器可能提交的 Windows 反斜杠路径。"""
    # 将反斜杠统一为正斜杠后交给 PurePosixPath 取最后一段，避免路径信息进入响应或键名。
    return PurePosixPath((value or "").replace("\\", "/")).name


def load_test_labels(manifest: Path) -> dict[str, tuple[int, str]]:
    """按文件名索引测试集标准标签；清单缺失或不可读时关闭对照功能。"""
    # labels: 文件名 -> (整数类别 ID, 清单中的相对路径)；同名文件以后出现者覆盖先出现者。
    labels = {}
    try:
        with Path(manifest).open(newline="", encoding="utf-8") as handle:
            # row: CSV DictReader 当前行，读取 relative_path 与 label 两列。
            for row in csv.DictReader(handle):
                relative_path = (row.get("relative_path") or "").strip()
                raw_label = (row.get("label") or "").strip()
                if not relative_path or not raw_label:
                    continue
                try:
                    # class_id: 将清单中的标签文本转成整数，非法行直接跳过。
                    class_id = int(raw_label)
                except ValueError:
                    continue
                # filename: 从相对路径提取纯文件名，用于与浏览器上传文件名匹配。
                filename = upload_filename(relative_path)
                if filename:
                    labels[filename] = (class_id, relative_path)
    except OSError as exc:
        # 对照清单仅用于展示，不应导致推理服务启动失败。
        LOGGER.warning("无法读取测试集标签文件 %s，将不展示标准结果对照: %s", manifest, exc)
        return {}
    return labels


class NoCacheStaticFiles(StaticFiles):
    """本地演示禁用浏览器缓存，避免后端重启后页面仍使用旧前端资源。"""

    def file_response(self, full_path, stat_result, scope, status_code=200):
        """包装静态文件响应并强制浏览器不缓存。

        参数:
            full_path: 静态文件绝对路径。
            stat_result: 文件状态信息，由父类用于生成响应头。
            scope: 当前 ASGI 请求作用域。
            status_code: 初始 HTTP 状态码，通常为 200。
        返回:
            父类生成的静态文件响应，附加 Cache-Control: no-store。
        """
        # response: 父类按文件内容/范围请求生成的 Starlette 响应对象。
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers["Cache-Control"] = "no-store"
        return response


def asset_version() -> str:
    """静态资源内容哈希；写入 index.html 的查询串，避免浏览器复用旧缓存。"""
    # digest: 依次纳入样式表和脚本字节的 SHA-256；前 12 位作为 ?v= 版本号。
    digest = hashlib.sha256()
    # name: 参与版本哈希的静态文件名；任一内容变化都会生成新版本查询串。
    for name in ("styles.css", "app.js"):
        digest.update((STATIC_DIR / name).read_bytes())
    return digest.hexdigest()[:12]


def decode_image(payload: bytes) -> Image.Image:
    """校验并解码上传字节为 RGB 图像。

    参数:
        payload: 请求上传的原始图片字节。
    返回:
        PIL.Image.Image: 转成 RGB 模式、与文件句柄解耦的图片对象。
    异常:
        ApiError: 非 PNG/JPEG 返回 415；解码失败返回 400。
    """
    try:
        # BytesIO 将内存字节伪装成文件；Image.open 先识别格式，image.load() 再真正解码全部像素。
        with Image.open(io.BytesIO(payload)) as image:
            # image_format: PIL 识别的真实图像格式，大写规范化后与允许集合比较。
            image_format = (image.format or "").upper()
            image.load()
            if image_format not in ALLOWED_FORMATS:
                raise ApiError(415, "unsupported_media_type", "仅支持 PNG 或 JPEG 图片")
            # 统一转 RGB，消除灰度/透明度通道差异，与训练预处理输入保持一致。
            return image.convert("RGB")
    except ApiError:
        raise
    except Exception as exc:
        raise ApiError(400, "invalid_image", "无法解码图片，请选择有效的 PNG 或 JPEG 文件") from exc


def create_app(run_dirs, *, runs_root=None, max_bytes: int = MAX_BYTES,
               loader=load_run, predictor=predict_image,
               test_manifest: Path | None = None) -> FastAPI:
    """创建 FastAPI 应用并注册预测接口、静态页面和异常处理。

    参数:
        run_dirs: 显式登记的运行目录列表。
        runs_root: 允许登记运行的根目录；默认仓库 outputs/runs。
        max_bytes: 单张图片上传上限，默认 MAX_BYTES。
        loader: 模型加载函数；测试可注入替身。
        predictor: 单图预测函数；测试可注入替身。
        test_manifest: 测试集标签清单路径；默认 metadata/splits/test.csv，仅用于显示真实标签。
    返回:
        FastAPI: 已绑定运行注册表和静态资源的应用实例。
    """
    # registry 管白名单与模型缓存；test_labels 是文件名到标准标签的可选索引。
    registry = RunRegistry(run_dirs, runs_root or ROOT / "outputs/runs",
                           loader=loader, predictor=predictor)
    test_labels = load_test_labels(test_manifest or TEST_MANIFEST)
    # 关闭自动文档端点，仅提供本项目需要的页面与两个 JSON API。
    app = FastAPI(title="交通标志识别", docs_url=None, redoc_url=None, openapi_url=None)
    # 把 registry 挂到应用状态，便于测试和 main() 读取登记结果。
    app.state.registry = registry

    @app.exception_handler(ApiError)
    async def handle_api_error(request, exc: ApiError):
        """将业务 ApiError 统一转换为带错误码的 JSON 响应。"""
        # request 参数由 FastAPI 注入，当前处理只依赖异常对象中的三个字段。
        return error_response(exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def handle_invalid_request(request, exc: RequestValidationError):
        """将缺少表单字段、类型不符等请求校验错误统一转为 400。"""
        return error_response(400, "invalid_request", "请求参数缺失或格式错误")

    @app.get("/api/bootstrap")
    async def bootstrap():
        """返回模型下拉选项和上传限制，供前端页面首次加载。"""
        return registry.bootstrap(max_bytes)

    @app.post("/api/predict")
    async def predict(run_id: str = Form(...), file: UploadFile = File(...)):
        """接收表单中的 run_id 与图片文件，完成校验、推理并返回结果。

        参数:
            run_id: 表单字段，必须属于启动时登记的白名单。
            file: multipart 上传的图片文件。
        返回:
            dict: 运行/模型信息、预测类别与置信度，以及可选的测试集标准答案对照。
        """
        if not registry.contains(run_id):
            raise ApiError(400, "unknown_run", "未登记的运行，请使用启动参数登记该运行")
        # filename 只保留纯文件名，用于可选的标准答案对照；payload 最多读取 max_bytes+1 字节。
        filename = upload_filename(file.filename)
        try:
            payload = await file.read(max_bytes + 1)
        except Exception as exc:
            LOGGER.exception("读取上传内容失败")
            raise ApiError(400, "invalid_request", "无法读取上传内容，请重试") from exc
        finally:
            await file.close()
        if len(payload) > max_bytes:
            # limit: 根据上限大小选择 MiB 或字节表述，形成可读的错误信息。
            limit = (f"{max_bytes / (1024 * 1024):g} MiB" if max_bytes >= 1024 * 1024
                     else f"{max_bytes} 字节")
            raise ApiError(413, "upload_too_large", f"图片超过 {limit} 限制")
        if not payload:
            raise ApiError(400, "invalid_image", "图片为空，请重新选择")
        # image: 通过真实格式检查并转换为 RGB 的 PIL 图像。
        image = decode_image(payload)
        try:
            # result: 注入的 predictor 返回的原始结果；之后仍需严格校验字段类型和范围。
            result = registry.predict(run_id, image)
        except ApiError:
            raise
        except Exception as exc:
            LOGGER.exception("预测请求处理失败")
            raise ApiError(500, "internal_error", "服务端处理请求失败，请稍后重试") from exc
        # artifacts: 对应运行的静态元数据，用于校验类别范围并取得类别名称表。
        artifacts = registry.info(run_id)
        # 先防御性判断 result 是否为字典，再提取三个核心字段。
        class_id = result.get("class_id") if isinstance(result, dict) else None
        class_name = result.get("class_name") if isinstance(result, dict) else None
        confidence = result.get("confidence") if isinstance(result, dict) else None
        # 拒绝 bool 冒充 int、越界类别、空名称、非有限或超出 [0,1] 的置信度。
        if (isinstance(class_id, bool) or not isinstance(class_id, int)
                or not 0 <= class_id < len(artifacts.class_names)
                or not isinstance(class_name, str) or not class_name.strip()
                or isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                or not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0):
            LOGGER.error("推理结果字段无效: %r", result)
            raise ApiError(500, "internal_error", "服务端处理请求失败，请稍后重试")
        # label: 若上传文件名恰好命中测试集清单，则得到 (标准类别 ID, 相对路径)，否则为 None。
        label = test_labels.get(filename) if filename else None
        # ground_truth: 仅作为演示对照返回；推理结果本身不依赖测试集标签。
        ground_truth = None
        if label is not None and 0 <= label[0] < len(artifacts.class_names):
            ground_truth = {"class_id": label[0],
                            "class_name": artifacts.class_names[label[0]],
                            "relative_path": label[1]}
        return {"run_id": artifacts.run_id, "model_name": artifacts.model_name,
                "class_id": class_id, "class_name": class_name, "confidence": float(confidence),
                "ground_truth": ground_truth}

    @app.get("/", include_in_schema=False)
    async def index():
        """返回同源托管的前端页面，并给 CSS/JS 链接追加内容版本号与禁缓存头。"""
        # version: 当前 styles.css 与 app.js 合并哈希的前 12 位。
        version = asset_version()
        # html: 原始页面模板；逐个把 /static/name 替换为带 ?v=version 的地址。
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        for name in ("styles.css", "app.js"):
            html = html.replace(f"/static/{name}", f"/static/{name}?v={version}")
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    # 静态资源同样禁用缓存；挂载点 /static 与页面中的资源路径一致。
    app.mount("/static", NoCacheStaticFiles(directory=STATIC_DIR), name="static")
    return app


def _finished_at(run_dir: Path) -> str:
    """读取运行结束时间（缺失时退化为创建时间），供自动发现排序。

    参数:
        run_dir: 候选运行目录。
    返回:
        str: 可排序的 ISO 时间字符串；无法读取或结构非法时返回空串。
    """
    try:
        # run: run.json 内容，优先使用 finished_at_utc，未完成运行回退 created_at_utc。
        run = read_json(run_dir / "run.json")
    except ContractError:
        return ""
    if not isinstance(run, dict):
        return ""
    return str(run.get("finished_at_utc") or run.get("created_at_utc") or "")


def discover_best_runs(runs_root: Path) -> list[Path]:
    """未传 --run 时，为每种模型挑选最新的、校验通过的 best.pdparams 运行。"""
    # runs_root: outputs/runs 绝对路径；selected: 按 SUPPORTED_MODELS 顺序选出的运行目录。
    runs_root = Path(runs_root).resolve()
    selected = []
    # model_name: 依次处理 resnet18、vgg11，每种模型独立选择一个最新有效运行。
    for model_name in SUPPORTED_MODELS:
        # candidates: 含 best.pdparams 的运行目录，按结束时间与目录名倒序排列（最新在前）。
        candidates = sorted(
            (checkpoint.parent.parent
             for checkpoint in (runs_root / model_name).glob("*/checkpoints/best.pdparams")),
            key=lambda run_dir: (_finished_at(run_dir), run_dir.name), reverse=True)
        # run_dir: 从新到旧尝试运行；只选中第一个通过完整契约校验的目录。
        for run_dir in candidates:
            try:
                inspect_run(run_dir)
            except (ContractError, OSError):
                continue
            selected.append(run_dir)
            break
        else:
            # for-else: 所有候选均校验失败或没有候选时，提示用户显式传入 --run。
            raise ContractError(
                f"未找到 {model_name} 可用的 best.pdparams，请检查 outputs/runs 或显式传入 --run")
    return selected


def main(argv=None) -> int:
    """本地 Web 推理面板命令行入口。

    参数:
        argv: 可选参数列表；为 None 时由 argparse 读取 sys.argv[1:]。
    返回:
        int: 0 表示服务正常退出；2 表示启动前运行发现/加载校验失败。
    """
    # parser: 注册显式运行目录、监听地址、端口和推理设备参数。
    parser = argparse.ArgumentParser(description="本地单图预测 Web 面板")
    parser.add_argument("--run", action="append",
                        help="已完成运行目录（outputs/runs/<model>/<run_id>），可重复传入；"
                             "省略时默认登记两种模型各自最新的 best.pdparams")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cpu", help="推理设备，默认 cpu")
    # args: 解析后的命令行命名空间。
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        # run_dirs: 优先使用显式 --run 列表；否则自动为两个模型各找一个最新有效运行。
        run_dirs = args.run or discover_best_runs(ROOT / "outputs/runs")
        # app: 创建时通过闭包把 --device 注入 load_run，前端无需感知推理设备。
        app = create_app(run_dirs, loader=lambda path: load_run(path, device=args.device))
    except (ContractError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    # registry: 应用状态中的已登记运行表，用于启动日志打印。
    registry = app.state.registry
    print(f"已登记 {len(registry.run_ids)} 个运行：{', '.join(registry.run_ids)}", flush=True)
    print(f"本地访问 http://{args.host}:{args.port}/", flush=True)

    import uvicorn
    # 启动单进程 ASGI 服务；Ctrl+C 由 uvicorn 处理后正常返回。
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

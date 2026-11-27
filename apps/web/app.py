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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from traffic_sign.config import ContractError, read_json
from traffic_sign.inference import RunArtifacts, inspect_run, load_run, predict_image

STATIC_DIR = Path(__file__).resolve().parent / "static"
TEST_MANIFEST = ROOT / "metadata/splits/test.csv"
SUPPORTED_MODELS = ("resnet18", "vgg11")
ACCEPT = ("image/png", "image/jpeg")
ALLOWED_FORMATS = {"PNG", "JPEG"}
MAX_BYTES = 10 * 1024 * 1024
LOGGER = logging.getLogger("traffic_sign.web")


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": {"code": code, "message": message}})


class RunRegistry:
    """把启动参数登记为不可变 run_id 白名单，并复用已加载的模型实例。"""

    def __init__(self, run_dirs, runs_root, *, loader=load_run, predictor=predict_image):
        self.runs_root = Path(runs_root).resolve()
        self.loader = loader
        self.predictor = predictor
        self._lock = threading.Lock()
        self._artifacts: dict[str, RunArtifacts] = {}
        self._checkpoints: dict[str, object] = {}
        self._order: list[str] = []
        for raw in run_dirs:
            path = Path(raw)
            path = (path if path.is_absolute() else Path.cwd() / path).resolve()
            self._register(path)
        if not self._order:
            raise ContractError("至少需要登记一个已完成运行")
        self.default_run_id = self._order[0]

    def _register(self, path: Path):
        if path.parent.parent != self.runs_root:
            raise ContractError(f"运行目录必须位于 outputs/runs/<model>/<run_id>: {path}")
        artifacts = inspect_run(path)
        if artifacts.model_name != path.parent.name:
            raise ContractError("运行目录的模型名与配置快照不一致")
        if artifacts.run_id in self._artifacts:
            raise ContractError(f"运行重复登记: {artifacts.run_id}")
        self._artifacts[artifacts.run_id] = artifacts
        self._order.append(artifacts.run_id)

    def contains(self, run_id: str) -> bool:
        return run_id in self._artifacts

    @property
    def run_ids(self) -> tuple[str, ...]:
        return tuple(self._order)

    def info(self, run_id: str) -> RunArtifacts:
        return self._artifacts[run_id]

    def bootstrap(self, max_bytes: int) -> dict:
        models = [{"run_id": run_id,
                   "model_name": self._artifacts[run_id].model_name,
                   "best_epoch": self._artifacts[run_id].best_epoch,
                   "val_accuracy": self._artifacts[run_id].val_accuracy,
                   "val_macro_f1": self._artifacts[run_id].val_macro_f1}
                  for run_id in self._order]
        return {"models": models,
                "upload": {"accept": list(ACCEPT), "max_bytes": max_bytes}}

    def predict(self, run_id: str, image: Image.Image) -> dict:
        if run_id not in self._artifacts:
            raise ApiError(400, "unknown_run", "未登记的运行，请使用启动参数登记该运行")
        # 单机单用户按串行推理设计；锁同时保护首次加载，避免重复加载大权重。
        with self._lock:
            checkpoint = self._checkpoints.get(run_id)
            if checkpoint is None:
                try:
                    checkpoint = self.loader(self._artifacts[run_id].run_dir)
                except Exception as exc:
                    LOGGER.exception("加载运行失败: %s", run_id)
                    raise ApiError(503, "inference_unavailable",
                                   "模型暂时不可用，请检查运行权重和推理环境") from exc
                self._checkpoints[run_id] = checkpoint
            try:
                return self.predictor(image, checkpoint)
            except Exception as exc:
                LOGGER.exception("运行推理失败: %s", run_id)
                raise ApiError(503, "inference_unavailable",
                               "推理暂时不可用，请稍后重试") from exc


def upload_filename(value: str | None) -> str:
    """只取文件名，兼容浏览器可能提交的 Windows 反斜杠路径。"""
    return PurePosixPath((value or "").replace("\\", "/")).name


def load_test_labels(manifest: Path) -> dict[str, tuple[int, str]]:
    """按文件名索引测试集标准标签；清单缺失或不可读时关闭对照功能。"""
    labels = {}
    try:
        with Path(manifest).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                relative_path = (row.get("relative_path") or "").strip()
                raw_label = (row.get("label") or "").strip()
                if not relative_path or not raw_label:
                    continue
                try:
                    class_id = int(raw_label)
                except ValueError:
                    continue
                filename = upload_filename(relative_path)
                if filename:
                    labels[filename] = (class_id, relative_path)
    except OSError as exc:
        LOGGER.warning("无法读取测试集标签文件 %s，将不展示标准结果对照: %s", manifest, exc)
        return {}
    return labels


class NoCacheStaticFiles(StaticFiles):
    """本地演示禁用浏览器缓存，避免后端重启后页面仍使用旧前端资源。"""

    def file_response(self, full_path, stat_result, scope, status_code=200):
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers["Cache-Control"] = "no-store"
        return response


def asset_version() -> str:
    """静态资源内容哈希；写入 index.html 的查询串，避免浏览器复用旧缓存。"""
    digest = hashlib.sha256()
    for name in ("styles.css", "app.js"):
        digest.update((STATIC_DIR / name).read_bytes())
    return digest.hexdigest()[:12]


def decode_image(payload: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(payload)) as image:
            image_format = (image.format or "").upper()
            image.load()
            if image_format not in ALLOWED_FORMATS:
                raise ApiError(415, "unsupported_media_type", "仅支持 PNG 或 JPEG 图片")
            return image.convert("RGB")
    except ApiError:
        raise
    except Exception as exc:
        raise ApiError(400, "invalid_image", "无法解码图片，请选择有效的 PNG 或 JPEG 文件") from exc


def create_app(run_dirs, *, runs_root=None, max_bytes: int = MAX_BYTES,
               loader=load_run, predictor=predict_image,
               test_manifest: Path | None = None) -> FastAPI:
    registry = RunRegistry(run_dirs, runs_root or ROOT / "outputs/runs",
                           loader=loader, predictor=predictor)
    test_labels = load_test_labels(test_manifest or TEST_MANIFEST)
    app = FastAPI(title="交通标志识别", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.registry = registry

    @app.exception_handler(ApiError)
    async def handle_api_error(request, exc: ApiError):
        return error_response(exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def handle_invalid_request(request, exc: RequestValidationError):
        return error_response(400, "invalid_request", "请求参数缺失或格式错误")

    @app.get("/api/bootstrap")
    async def bootstrap():
        return registry.bootstrap(max_bytes)

    @app.post("/api/predict")
    async def predict(run_id: str = Form(...), file: UploadFile = File(...)):
        if not registry.contains(run_id):
            raise ApiError(400, "unknown_run", "未登记的运行，请使用启动参数登记该运行")
        filename = upload_filename(file.filename)
        try:
            payload = await file.read(max_bytes + 1)
        except Exception as exc:
            LOGGER.exception("读取上传内容失败")
            raise ApiError(400, "invalid_request", "无法读取上传内容，请重试") from exc
        finally:
            await file.close()
        if len(payload) > max_bytes:
            limit = (f"{max_bytes / (1024 * 1024):g} MiB" if max_bytes >= 1024 * 1024
                     else f"{max_bytes} 字节")
            raise ApiError(413, "upload_too_large", f"图片超过 {limit} 限制")
        if not payload:
            raise ApiError(400, "invalid_image", "图片为空，请重新选择")
        image = decode_image(payload)
        try:
            result = registry.predict(run_id, image)
        except ApiError:
            raise
        except Exception as exc:
            LOGGER.exception("预测请求处理失败")
            raise ApiError(500, "internal_error", "服务端处理请求失败，请稍后重试") from exc
        artifacts = registry.info(run_id)
        class_id = result.get("class_id") if isinstance(result, dict) else None
        class_name = result.get("class_name") if isinstance(result, dict) else None
        confidence = result.get("confidence") if isinstance(result, dict) else None
        if (isinstance(class_id, bool) or not isinstance(class_id, int)
                or not 0 <= class_id < len(artifacts.class_names)
                or not isinstance(class_name, str) or not class_name.strip()
                or isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                or not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0):
            LOGGER.error("推理结果字段无效: %r", result)
            raise ApiError(500, "internal_error", "服务端处理请求失败，请稍后重试")
        label = test_labels.get(filename) if filename else None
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
        version = asset_version()
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        for name in ("styles.css", "app.js"):
            html = html.replace(f"/static/{name}", f"/static/{name}?v={version}")
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    app.mount("/static", NoCacheStaticFiles(directory=STATIC_DIR), name="static")
    return app


def _finished_at(run_dir: Path) -> str:
    try:
        run = read_json(run_dir / "run.json")
    except ContractError:
        return ""
    if not isinstance(run, dict):
        return ""
    return str(run.get("finished_at_utc") or run.get("created_at_utc") or "")


def discover_best_runs(runs_root: Path) -> list[Path]:
    """未传 --run 时，为每种模型挑选最新的、校验通过的 best.pdparams 运行。"""
    runs_root = Path(runs_root).resolve()
    selected = []
    for model_name in SUPPORTED_MODELS:
        candidates = sorted(
            (checkpoint.parent.parent
             for checkpoint in (runs_root / model_name).glob("*/checkpoints/best.pdparams")),
            key=lambda run_dir: (_finished_at(run_dir), run_dir.name), reverse=True)
        for run_dir in candidates:
            try:
                inspect_run(run_dir)
            except (ContractError, OSError):
                continue
            selected.append(run_dir)
            break
        else:
            raise ContractError(
                f"未找到 {model_name} 可用的 best.pdparams，请检查 outputs/runs 或显式传入 --run")
    return selected


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="本地单图预测 Web 面板")
    parser.add_argument("--run", action="append",
                        help="已完成运行目录（outputs/runs/<model>/<run_id>），可重复传入；"
                             "省略时默认登记两种模型各自最新的 best.pdparams")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cpu", help="推理设备，默认 cpu")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        run_dirs = args.run or discover_best_runs(ROOT / "outputs/runs")
        app = create_app(run_dirs, loader=lambda path: load_run(path, device=args.device))
    except (ContractError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    registry = app.state.registry
    print(f"已登记 {len(registry.run_ids)} 个运行：{', '.join(registry.run_ids)}", flush=True)
    print(f"本地访问 http://{args.host}:{args.port}/", flush=True)

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

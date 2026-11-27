"""Web API 合同、上传边界和静态资源检查；推理使用替身，不依赖真实权重。"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_sign.config import ContractError, json_hash

HAS_PADDLE = importlib.util.find_spec("paddle") is not None
HAS_WEB = all(importlib.util.find_spec(name) is not None
              for name in ("fastapi", "uvicorn", "multipart", "httpx"))
if HAS_WEB:
    from fastapi.testclient import TestClient

    MODULE_SPEC = importlib.util.spec_from_file_location(
        "traffic_sign_web_app", ROOT / "apps/web/app.py")
    web_app = importlib.util.module_from_spec(MODULE_SPEC)
    MODULE_SPEC.loader.exec_module(web_app)


def image_bytes(image_format="PNG", color=(210, 40, 40)):
    from PIL import Image
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format=image_format)
    return buffer.getvalue()


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def make_run(runs_root: Path, model: str, run_id: str, *, metrics=True) -> Path:
    run_dir = runs_root / model / run_id
    (run_dir / "inputs").mkdir(parents=True)
    (run_dir / "checkpoints").mkdir()
    config = {"dataset": {"num_classes": 43},
              "model": {"name": model, "pretrained": False}}
    write_json(run_dir / "config.resolved.json", config)
    labels = [{"class_id": index, "name_en": f"class-{index}", "name_zh": f"测试类别{index}"}
              for index in range(43)]
    label_payload = json.dumps(labels, ensure_ascii=False).encode("utf-8")
    (run_dir / "inputs/label_map.json").write_bytes(label_payload)
    weights = b"fake-best-weights"
    (run_dir / "checkpoints/best.pdparams").write_bytes(weights)
    write_json(run_dir / "provenance.json", {
        "config_sha256": json_hash(config),
        "input_sha256": {"label_map.json": hashlib.sha256(label_payload).hexdigest()},
    })
    write_json(run_dir / "summary.json", {
        "run_id": run_id,
        "best_epoch": 3,
        "best_metrics": ({"val_accuracy": 0.987, "val_macro_f1": 0.981} if metrics else {}),
        "best_checkpoint_sha256": hashlib.sha256(weights).hexdigest(),
    })
    write_json(run_dir / "run.json", {"run_id": run_id, "status": "completed", "kind": "formal"})
    return run_dir


@unittest.skipUnless(HAS_WEB, "安装 requirements.txt 后运行 Web 合同检查")
class WebContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.runs_root = self.root / "outputs/runs"
        self.vgg_run_id = "VGG11_TEST_001"
        self.resnet_run_id = "RESNET18_TEST_001"
        self.vgg = make_run(self.runs_root, "vgg11", self.vgg_run_id)
        self.resnet = make_run(self.runs_root, "resnet18", self.resnet_run_id)
        self.loaded = []
        self.seen = {}

        def loader(run_dir):
            self.loaded.append(Path(run_dir))
            return {"run_dir": Path(run_dir)}

        def predictor(image, checkpoint):
            self.seen["image"] = image
            self.seen["checkpoint"] = checkpoint
            return {"class_id": 7, "class_name": "测试类别7", "confidence": 0.75}

        self.client = TestClient(web_app.create_app(
            [self.vgg, self.resnet], runs_root=self.runs_root,
            loader=loader, predictor=predictor))

    def tearDown(self):
        self.temporary.cleanup()

    def post(self, run_id, payload, filename="sign.png", content_type="image/png"):
        return self.client.post("/api/predict", data={"run_id": run_id},
                                files={"file": (filename, payload, content_type)})

    def test_bootstrap_lists_registered_runs_in_startup_order(self):
        response = self.client.get("/api/bootstrap")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual([item["run_id"] for item in payload["models"]],
                         [self.vgg_run_id, self.resnet_run_id])
        self.assertEqual(payload["models"][0]["model_name"], "vgg11")
        self.assertEqual(payload["models"][0]["best_epoch"], 3)
        self.assertAlmostEqual(payload["models"][0]["val_accuracy"], 0.987)
        self.assertAlmostEqual(payload["models"][0]["val_macro_f1"], 0.981)
        self.assertEqual(payload["upload"], {"accept": ["image/png", "image/jpeg"],
                                             "max_bytes": 10 * 1024 * 1024})

    def test_missing_metrics_are_null_not_zero(self):
        run = make_run(self.runs_root, "vgg11", "VGG11_TEST_NO_METRICS", metrics=False)
        client = TestClient(web_app.create_app(
            [run], runs_root=self.runs_root, loader=lambda path: {}, predictor=lambda image, ckpt: {}))
        payload = client.get("/api/bootstrap").json()
        self.assertIsNone(payload["models"][0]["val_accuracy"])
        self.assertIsNone(payload["models"][0]["val_macro_f1"])

    def test_png_and_jpeg_prediction_reuse_loaded_checkpoint(self):
        for image_format, filename in (("PNG", "sign.png"), ("JPEG", "sign.jpg")):
            with self.subTest(image_format=image_format):
                response = self.post(self.vgg_run_id, image_bytes(image_format),
                                     filename=filename)
                self.assertEqual(response.status_code, 200, response.text)
                payload = response.json()
                self.assertEqual(payload["run_id"], self.vgg_run_id)
                self.assertEqual(payload["model_name"], "vgg11")
                self.assertEqual(payload["class_id"], 7)
                self.assertEqual(payload["class_name"], "测试类别7")
                self.assertEqual(payload["confidence"], 0.75)
                self.assertEqual(self.seen["image"].mode, "RGB")
                self.assertEqual(self.seen["image"].size, (8, 8))
        self.assertEqual(self.loaded, [self.vgg.resolve()])

    def test_test_set_filename_returns_ground_truth(self):
        manifest = self.root / "metadata/splits/test.csv"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(
            "sample_id,relative_path,label,track_id,file_sha256\n"
            "test_00007,Test/00007.png,7,,\n"
            "test_00008,Test/00008.png,8,,\n", encoding="utf-8")
        client = TestClient(web_app.create_app(
            [self.vgg], runs_root=self.runs_root, test_manifest=manifest,
            loader=lambda path: {},
            predictor=lambda image, ckpt: {"class_id": 7, "class_name": "测试类别7",
                                           "confidence": 0.75}))
        with self.subTest(filename="00007.png"):
            response = client.post("/api/predict", data={"run_id": self.vgg_run_id},
                                   files={"file": ("00007.png", image_bytes(), "image/png")})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["ground_truth"],
                             {"class_id": 7, "class_name": "测试类别7",
                              "relative_path": "Test/00007.png"})
        with self.subTest(filename="00008.png"):
            response = client.post("/api/predict", data={"run_id": self.vgg_run_id},
                                   files={"file": ("00008.png", image_bytes(), "image/png")})
            self.assertEqual(response.json()["ground_truth"],
                             {"class_id": 8, "class_name": "测试类别8",
                              "relative_path": "Test/00008.png"})
        with self.subTest(filename="other.png"):
            response = client.post("/api/predict", data={"run_id": self.vgg_run_id},
                                   files={"file": ("other.png", image_bytes(), "image/png")})
            self.assertIsNone(response.json()["ground_truth"])

    def test_unknown_run_is_rejected_before_file_processing(self):
        response = self.post("NOT_REGISTERED", image_bytes())
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "unknown_run")

    def test_missing_fields_and_empty_file_are_invalid(self):
        with self.subTest(field="run_id"):
            response = self.client.post("/api/predict",
                                        files={"file": ("sign.png", image_bytes(), "image/png")})
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["error"]["code"], "invalid_request")
        with self.subTest(field="file"):
            response = self.client.post("/api/predict", data={"run_id": self.vgg_run_id})
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["error"]["code"], "invalid_request")
        with self.subTest(field="empty"):
            response = self.post(self.vgg_run_id, b"")
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["error"]["code"], "invalid_image")

    def test_corrupt_and_unsupported_images_are_separated(self):
        response = self.post(self.vgg_run_id, b"not an image")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "invalid_image")
        # 扩展名和 MIME 伪装不能绕过内容校验。
        response = self.post(self.vgg_run_id, image_bytes("GIF"), filename="sign.png")
        self.assertEqual(response.status_code, 415)
        self.assertEqual(response.json()["error"]["code"], "unsupported_media_type")

    def test_oversized_upload_is_rejected_by_server_limit(self):
        client = TestClient(web_app.create_app(
            [self.vgg], runs_root=self.runs_root, max_bytes=64,
            loader=lambda path: {}, predictor=lambda image, ckpt: {}))
        response = client.post("/api/predict", data={"run_id": self.vgg_run_id},
                               files={"file": ("sign.png", b"x" * 65, "image/png")})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["error"]["code"], "upload_too_large")
        self.assertEqual(client.get("/api/bootstrap").json()["upload"]["max_bytes"], 64)

    def test_inference_failures_return_service_unavailable(self):
        def failing_loader(path):
            raise RuntimeError("load failed")

        client = TestClient(web_app.create_app(
            [self.vgg], runs_root=self.runs_root,
            loader=failing_loader,
            predictor=lambda image, ckpt: {"class_id": 0, "class_name": "x", "confidence": 0.5}))
        response = client.post("/api/predict", data={"run_id": self.vgg_run_id},
                               files={"file": ("sign.png", image_bytes(), "image/png")})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "inference_unavailable")

        def failing_predictor(image, ckpt):
            raise RuntimeError("predict failed")

        client = TestClient(web_app.create_app(
            [self.vgg], runs_root=self.runs_root,
            loader=lambda path: {}, predictor=failing_predictor))
        response = client.post("/api/predict", data={"run_id": self.vgg_run_id},
                               files={"file": ("sign.png", image_bytes(), "image/png")})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "inference_unavailable")

    def test_malformed_inference_result_is_internal_error(self):
        client = TestClient(web_app.create_app(
            [self.vgg], runs_root=self.runs_root,
            loader=lambda path: {},
            predictor=lambda image, ckpt: {"class_id": 99, "class_name": "越界",
                                           "confidence": 1.5}))
        response = client.post("/api/predict", data={"run_id": self.vgg_run_id},
                               files={"file": ("sign.png", image_bytes(), "image/png")})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["error"]["code"], "internal_error")

    def test_startup_rejects_unusable_runs_and_paths_outside_whitelist(self):
        interrupted = make_run(self.runs_root, "vgg11", "VGG11_INTERRUPTED")
        write_json(interrupted / "run.json",
                   {"run_id": "VGG11_INTERRUPTED", "status": "interrupted", "kind": "formal"})
        with self.assertRaisesRegex(ContractError, "已完成"):
            web_app.create_app([interrupted], runs_root=self.runs_root)
        outside = make_run(self.root / "elsewhere", "vgg11", "VGG11_OUTSIDE")
        with self.assertRaisesRegex(ContractError, "outputs/runs"):
            web_app.create_app([outside], runs_root=self.runs_root)
        mismatched = make_run(self.runs_root, "vgg11", "VGG11_MISMATCH")
        config = json.loads((mismatched / "config.resolved.json").read_text(encoding="utf-8"))
        config["model"]["name"] = "resnet18"
        write_json(mismatched / "config.resolved.json", config)
        write_json(mismatched / "provenance.json", {
            "config_sha256": json_hash(config),
            "input_sha256": {"label_map.json": hashlib.sha256(
                (mismatched / "inputs/label_map.json").read_bytes()).hexdigest()},
        })
        with self.assertRaisesRegex(ContractError, "模型名"):
            web_app.create_app([mismatched], runs_root=self.runs_root)
        with self.assertRaisesRegex(ContractError, "重复"):
            web_app.create_app([self.vgg, self.vgg], runs_root=self.runs_root)

    def test_static_page_and_assets_are_local(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertEqual(response.headers["cache-control"], "no-store")
        html = response.text
        for marker in ('id="run-select"', 'id="file-input"', 'id="result"',
                       'id="predict-button"', 'id="reset-button"',
                       'id="ground-truth"'):
            self.assertIn(marker, html)
        for name in ("styles.css", "app.js"):
            self.assertIn(f"/static/{name}?v=", html)
        versioned = self.client.get("/static/app.js?v=test")
        self.assertEqual(versioned.status_code, 200)
        self.assertEqual(versioned.headers["cache-control"], "no-store")
        for path, content_type in (("/static/styles.css", "text/css"),
                                   ("/static/app.js", "javascript")):
            asset = self.client.get(path)
            self.assertEqual(asset.status_code, 200)
            self.assertIn(content_type, asset.headers["content-type"])
            self.assertEqual(asset.headers["cache-control"], "no-store")
            text = asset.text
            self.assertNotIn("http://", text)
            self.assertNotIn("https://", text)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)

    def test_prediction_response_error_shape_is_stable(self):
        response = self.post(self.vgg_run_id, b"")
        self.assertEqual(set(response.json()), {"error"})
        self.assertEqual(set(response.json()["error"]), {"code", "message"})
        self.assertTrue(response.json()["error"]["message"])


@unittest.skipUnless(HAS_WEB and HAS_PADDLE, "安装 requirements.txt 后运行推理合同检查")
class InferenceContractTests(unittest.TestCase):
    def test_predict_image_uses_shared_transform_and_label_order(self):
        import numpy as np
        import paddle
        from PIL import Image
        from traffic_sign.inference import predict_image

        class FakeModel(paddle.nn.Layer):
            def forward(self, inputs):
                logits = paddle.zeros([inputs.shape[0], 3], dtype="float32")
                logits[:, 1] = 6.0
                return logits

        class FakeTransform:
            def __call__(self, image):
                self.image = image
                return np.zeros((3, 6, 6), dtype=np.float32)

        checkpoint = SimpleNamespace(model=FakeModel(), transform=FakeTransform(),
                                     artifacts=SimpleNamespace(class_names=("甲", "乙", "丙")))
        result = predict_image(Image.new("RGB", (8, 8), (10, 20, 30)), checkpoint)
        self.assertEqual(result["class_id"], 1)
        self.assertEqual(result["class_name"], "乙")
        self.assertGreater(result["confidence"], 0.99)
        self.assertEqual(checkpoint.transform.image.mode, "RGB")
        with self.assertRaises(ContractError):
            predict_image(b"not-an-image", checkpoint)


if __name__ == "__main__":
    unittest.main()

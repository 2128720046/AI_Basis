"""Paddle 迁移的真实小批次验收；所有合成数据和权重仅写系统临时目录。"""
from __future__ import annotations
import copy
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from traffic_sign.config import ContractError, load_config

HAS_PADDLE = importlib.util.find_spec("paddle") is not None
if HAS_PADDLE:
    os.environ["FLAGS_cudnn_deterministic"] = "1"
    import numpy as np
    import paddle
    from PIL import Image
    from traffic_sign.data.dataset import build_transforms
    from traffic_sign.models import build_model
    from traffic_sign.training.train import atomic_save, build_optimizer, checked_loss, main, set_seed
    from traffic_sign.evaluation.metrics import compute_metrics
    from traffic_sign.evaluation.evaluate import main as evaluate_main


class BootstrapTests(unittest.TestCase):
    def test_cpu_threads_are_configured_before_framework_import(self):
        from traffic_sign.training.bootstrap import configure_cpu_environment
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "99", "MKL_NUM_THREADS": "99"}):
            threads = configure_cpu_environment(["--root", str(ROOT)])
            self.assertEqual(threads, 8)
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "FLAGS_paddle_num_threads"):
                self.assertEqual(os.environ[name], "8")


@unittest.skipUnless(HAS_PADDLE, "安装 requirements.txt 后运行 Paddle 验收")
class PaddleMigrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        paddle.set_device("cpu")
        paddle.set_flags({"FLAGS_paddle_num_threads": 2})

    def test_both_models_backward_and_weight_roundtrip(self):
        for model_name in ("resnet18", "vgg11"):
            with self.subTest(model=model_name), tempfile.TemporaryDirectory() as temp:
                set_seed(20261109)
                config = load_config(ROOT, model_name)
                model = build_model(config)
                x = paddle.randn([2, 3, 96, 96])
                y = paddle.to_tensor([0, 42], dtype="int64")
                optimizer = build_optimizer(config, model)
                before = model.parameters()[-1].numpy().copy()
                logits = model(x)
                self.assertEqual(list(logits.shape), [2, 43])
                loss = checked_loss(paddle.nn.CrossEntropyLoss(), logits, y)
                loss.backward()
                optimizer.step()
                self.assertFalse(np.array_equal(before, model.parameters()[-1].numpy()))
                model.eval()
                expected = model(x).numpy()
                path = Path(temp) / "model.pdparams"
                atomic_save(model.state_dict(), path)
                replacement = build_model(config)
                replacement.set_state_dict(paddle.load(str(path)))
                replacement.eval()
                np.testing.assert_allclose(expected, replacement(x).numpy(), rtol=1e-6, atol=1e-6)
                self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_resnet_stem_pool_stride_preserves_channels_and_parameter_count(self):
        config = load_config(ROOT, "resnet18")
        with paddle.no_grad():
            x = paddle.ones([1, 3, 96, 96])
            for stride, size in ((None, 24), (2, 24), (1, 48)):
                with self.subTest(stride=stride):
                    if stride is None:
                        config["model"].pop("resnet_stem_pool_stride")
                    else:
                        config["model"]["resnet_stem_pool_stride"] = stride
                    model = build_model(config)
                    model.eval()
                    feature = model.maxpool(model.relu(model.bn1(model.conv1(x))))
                    self.assertEqual(list(feature.shape), [1, 64, size, size])
                    self.assertEqual(list(model(x).shape), [1, 43])
                    self.assertEqual(sum(p.numel().item() for p in model.parameters()), 11208171)

    def test_preprocessing_uses_config_scale_and_is_repeatable(self):
        config = load_config(ROOT, "resnet18")
        config["preprocess"].update(input_size=[32, 48], scale=0.01, mean=[0, 0, 0], std=[1, 1, 1])
        transform = build_transforms(config, False)
        image = Image.new("RGB", (10, 10), (100, 50, 25))
        first = transform(image)
        self.assertEqual(first.shape, (3, 48, 32))
        self.assertEqual(first.dtype, np.float32)
        np.testing.assert_array_equal(first, transform(image))
        np.testing.assert_allclose(first[:, 24, 16], [1, .5, .25])

    def test_macro_metrics_include_all_classes(self):
        metrics = compute_metrics([0], [0], 43)
        self.assertAlmostEqual(metrics["macro_f1"], 1/43)
        with self.assertRaises(ValueError):
            compute_metrics([], [])

    def fixture(self, root):
        shutil.copytree(ROOT / "configs", root / "configs")
        # 临时合成数据使用较小输入；不修改正式配置。
        base = json.loads((root / "configs/base.json").read_text(encoding="utf-8"))
        base["preprocess"]["input_size"] = [32, 32]
        (root / "configs/base.json").write_text(json.dumps(base), encoding="utf-8")
        (root / "configs/test-override.json").write_text(json.dumps({
            "training": {"epochs": 1}, "runtime": {"cpu_threads": 2}}), encoding="utf-8")
        metadata = root / "metadata"
        (metadata / "splits").mkdir(parents=True)
        labels = [{"class_id": i, "name_en": f"test-{i}", "name_zh": f"测试{i}"} for i in range(43)]
        (metadata / "label_map.json").write_text(json.dumps(labels), encoding="utf-8")
        for split in ("train", "val", "test"):
            rows = []
            for i in range(43):
                path = root / "data/gtsrb" / split / f"{i}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (24, 20), (i*5, {"train": 20, "val": 40, "test": 60}[split], 50)).save(path)
                rows.append({"sample_id": f"{split}-{i}", "relative_path": f"{split}/{i}.png",
                    "label": i, "track_id": f"{i}:{split}" if split != "test" else "",
                    "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            with (metadata / f"splits/{split}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        summary = {"source_url": "synthetic-test-only", "acquired_at_utc": "2026-11-16T00:00:00Z",
            "archive_sha256": "a"*64, "split_algorithm": "synthetic-test-only", "split_seed": 20261109,
            "counts": {s: 43 for s in ("train", "val", "test")},
            "class_counts": {s: {str(i): 1 for i in range(43)} for s in ("train", "val", "test")},
            "excluded_samples": []}
        (metadata / "dataset_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        for args in (("init",), ("add", "configs", "metadata"),
                     ("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", "commit", "-m", "fixture")):
            subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)

    def test_end_to_end_resnet_and_evaluation_use_run_snapshots(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.fixture(root)
            profile_path = root / "configs/test-override.json"
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
            profile["model"] = {"resnet_stem_pool_stride": 1}
            profile_path.write_text(json.dumps(profile), encoding="utf-8")
            with patch.object(sys, "argv", ["train", "--root", str(root), "--config", "configs/test-override.json"]):
                main(expected_model="resnet18")
            runs = list((root / "outputs/runs/resnet18").iterdir())
            self.assertEqual(len(runs), 1)
            run = runs[0]
            self.assertEqual(json.loads((run / "run.json").read_text(encoding="utf-8"))["status"], "completed")
            snapshot = json.loads((run / "config.resolved.json").read_text(encoding="utf-8"))
            self.assertEqual(snapshot["model"]["resnet_stem_pool_stride"], 1)
            self.assertIn("MaxPool2D(kernel_size=3, stride=1, padding=1)",
                          (run / "model.txt").read_text(encoding="utf-8"))
            state = paddle.load(str(run / "checkpoints/last.state.pkl"))
            self.assertEqual(state["completed_epochs"], 1)
            self.assertEqual(state["epoch"], 2)
            self.assertIn("optimizer", state)
            self.assertIn("paddle_rng", state)
            # 改回覆盖配置并破坏共享清单后，评估仍应按运行快照重建。
            profile.pop("model")
            profile_path.write_text(json.dumps(profile), encoding="utf-8")
            (root / "metadata/splits/val.csv").write_text("changed", encoding="utf-8")
            with (patch.object(sys, "argv", ["evaluate", "--root", str(root), "--run", str(run), "--split", "val"]),
                  patch("traffic_sign.evaluation.evaluate.build_model", wraps=build_model) as eval_builder):
                evaluate_main()
            eval_builder.assert_called_once_with(snapshot)
            with (run / "evaluation/val/predictions.csv").open(encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                predictions = list(reader)
                self.assertEqual(len(reader.fieldnames), 47)
                self.assertEqual(len(predictions), 43)
            # 历史测试训练即使可重载权重，也不能在官方测试集上评估。
            record_path = run / "run.json"
            record = json.loads(record_path.read_text(encoding="utf-8"))
            record["kind"] = "stage"
            record_path.write_text(json.dumps(record), encoding="utf-8")
            with patch.object(sys, "argv", ["evaluate", "--root", str(root), "--run", str(run), "--split", "test"]):
                with self.assertRaisesRegex(ContractError, "禁止"):
                    evaluate_main()

    def test_missing_image_marks_run_failed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.fixture(root)
            (root / "data/gtsrb/train/0.png").unlink()
            with patch.object(sys, "argv", ["train", "--root", str(root), "--config", "configs/test-override.json"]):
                with self.assertRaises(Exception):
                    main()
            run = next((root / "outputs/runs/resnet18").iterdir())
            self.assertEqual(json.loads((run / "run.json").read_text(encoding="utf-8"))["status"], "failed")
            self.assertFalse((run / "summary.json").exists())
            self.assertTrue((run / "console.log").is_file())


@unittest.skipUnless(HAS_PADDLE, "安装 requirements.txt 后运行断点验收")
class ResumeTests(unittest.TestCase):
    fixture = PaddleMigrationTests.fixture

    @classmethod
    def setUpClass(cls):
        paddle.set_device("cpu")
        paddle.set_flags({"FLAGS_paddle_num_threads": 2})

    def resume_fixture(self, root):
        self.fixture(root)
        profile = {"training": {"epochs": 2, "batch_size": 16},
            "preprocess": {"augmentation": {"enabled": True}},
            "runtime": {"cpu_threads": 2, "step_log_every": 1, "checkpoint_every_steps": 1}}
        (root / "configs/test-override.json").write_text(json.dumps(profile), encoding="utf-8")

    def run_training(self, root, resume=None, model="resnet18", previous=False):
        argv = ["train", "--root", str(root), "--owner", "test"]
        argv += ["--resume", str(resume)] if resume else ["--config", "configs/test-override.json"]
        if previous:
            argv += ["--resume-point", "previous"]
        with patch.object(sys, "argv", argv):
            main(expected_model=model)

    def test_new_process_resumes_abrupt_exit_for_resnet_and_vgg_dropout(self):
        # os._exit 不执行 finally，模拟终端退出/进程消失，验证系统自动释放运行锁。
        for model_name in ("resnet18", "vgg11"):
            with self.subTest(model=model_name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                self.resume_fixture(root)
                threads = 8 if model_name == "resnet18" else 2
                profile_path = root / "configs/test-override.json"
                profile = json.loads(profile_path.read_text(encoding="utf-8"))
                profile["runtime"]["cpu_threads"] = threads
                if model_name == "resnet18":
                    profile["model"] = {"resnet_stem_pool_stride": 1}
                profile_path.write_text(json.dumps(profile), encoding="utf-8")
                env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8",
                           OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
                           FLAGS_paddle_num_threads=str(threads), OMP_DYNAMIC="FALSE")
                command = [sys.executable, "-m", "traffic_sign.training.train", "--root", str(root),
                           "--model", model_name, "--config", "configs/test-override.json"]
                result = subprocess.run(command, env=env, capture_output=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
                directory = root / "outputs/runs" / model_name
                baseline = next(directory.iterdir())
                stop_script = """import os,sys
from traffic_sign.training import train
original=train.save_checkpoint
def save(run,model,optimizer,state):
    result=original(run,model,optimizer,state)
    if state['global_step']==1:
        os._exit(17)
    return result
train.save_checkpoint=save
train.main()
"""
                result = subprocess.run([sys.executable, "-c", stop_script, *command[3:]],
                    env=env, capture_output=True, timeout=120)
                self.assertEqual(result.returncode, 17, result.stderr.decode("utf-8", "replace"))
                parent = next(p for p in directory.iterdir() if p != baseline)
                self.assertEqual(json.loads((parent / "run.json").read_text(encoding="utf-8"))["status"], "running")
                resume_script = "import faulthandler;faulthandler.dump_traceback_later(60, repeat=True);from traffic_sign.training.train import main;main()"
                try:
                    result = subprocess.run([sys.executable, "-c", resume_script, "--root", str(root),
                        "--resume", str(parent)], env=env, capture_output=True, timeout=120)
                except subprocess.TimeoutExpired as exc:
                    self.fail(f"resume timed out: {(exc.stdout or b'').decode('utf-8', 'replace')}\n"
                              f"{(exc.stderr or b'').decode('utf-8', 'replace')}")
                self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
                child = next(p for p in directory.iterdir() if p not in (baseline, parent))
                self.assertEqual((child / "config.resolved.json").read_bytes(),
                                 (parent / "config.resolved.json").read_bytes())
                for name in ("best.pdparams", "last.pdparams"):
                    expected = paddle.load(str(baseline / "checkpoints" / name))
                    actual = paddle.load(str(child / "checkpoints" / name))
                    for key in expected:
                        np.testing.assert_array_equal(expected[key].numpy(), actual[key].numpy())
                expected = json.loads((baseline / "summary.json").read_text(encoding="utf-8"))
                actual = json.loads((child / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(expected["best_metrics"], actual["best_metrics"])

    def test_interrupted_resume_matches_uninterrupted_weights_optimizer_and_metrics(self):
        from traffic_sign.training import train
        from traffic_sign.training.checkpoints import checkpoint_record, load_checkpoint
        from traffic_sign.run_management import file_hash
        # 覆盖轮中、训练结束验证前、轮次提交后、最后提交但未写 summary 四种中断。
        for position in ("mid_batch", "before_validation", "epoch_boundary", "final_commit"):
            with self.subTest(position=position), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                self.resume_fixture(root)
                self.run_training(root)
                continuous = next((root / "outputs/runs/resnet18").iterdir())
                original_save = train.save_checkpoint

                def stop_after_commit(run, model, optimizer, state):
                    result = original_save(run, model, optimizer, state)
                    should_stop = ((position == "mid_batch" and state["global_step"] == 1)
                        or (position == "before_validation" and state["batch_in_epoch"] == 3)
                        or (position == "epoch_boundary" and state["completed_epochs"] == 1)
                        or (position == "final_commit" and state["completed_epochs"] == 2))
                    if should_stop:
                        raise KeyboardInterrupt("simulated-disconnect")
                    return result

                with patch.object(train, "save_checkpoint", side_effect=stop_after_commit):
                    with self.assertRaises(KeyboardInterrupt):
                        self.run_training(root)
                parent = next(p for p in (root / "outputs/runs/resnet18").iterdir() if p != continuous)
                parent_state = (parent / "run.json").read_bytes()
                parent_pointer = (parent / "checkpoints/latest.json").read_bytes()
                # 共享清单后续改变不影响恢复；父快照仍是唯一输入来源。
                (root / "metadata/splits/val.csv").write_text("changed", encoding="utf-8")
                self.run_training(root, resume=parent)
                child = next(p for p in parent.parent.iterdir() if p not in (parent, continuous))
                self.assertEqual((parent / "run.json").read_bytes(), parent_state)
                self.assertEqual((parent / "checkpoints/latest.json").read_bytes(), parent_pointer)
                self.assertEqual(json.loads((child / "run.json").read_text(encoding="utf-8"))["parent_run_id"], parent.name)
                expected, expected_dir = load_checkpoint(continuous)
                actual, actual_dir = load_checkpoint(child)
                for name in ("last.pdparams", "best.pdparams"):
                    expected_weights = paddle.load(str(expected_dir / name))
                    actual_weights = paddle.load(str(actual_dir / name))
                    for key in expected_weights:
                        np.testing.assert_array_equal(expected_weights[key].numpy(), actual_weights[key].numpy())
                self.assertEqual(actual["global_step"], 6)
                self.assertEqual(actual["total_train_samples_seen"], 86)
                self.assertEqual(actual["best_metrics"], expected["best_metrics"])
                for a, e in zip(actual["history"], expected["history"]):
                    for key in ("epoch", "global_step", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1"):
                        self.assertEqual(a[key], e[key])
                def compare_optimizer(a, e):
                    if isinstance(e, dict):
                        # Paddle 内部自动变量名随进程内模型实例改变，按存储顺序比数值。
                        self.assertEqual(len(a), len(e))
                        for av, ev in zip(a.values(), e.values()):
                            compare_optimizer(av, ev)
                    elif isinstance(e, paddle.Tensor):
                        np.testing.assert_array_equal(a.numpy(), e.numpy())
                    else:
                        self.assertEqual(a, e)
                compare_optimizer(actual["optimizer"], expected["optimizer"])
                self.assertTrue((child / "training_curves.png").is_file())
                self.assertEqual(len(list(csv.DictReader((child / "metrics_history.csv").read_text(encoding="utf-8").splitlines()))), 2)
                with self.assertRaisesRegex(ContractError, "已完成"):
                    self.run_training(root, resume=child)

    def test_corrupt_checkpoint_and_active_run_are_rejected(self):
        from traffic_sign.training import train
        from traffic_sign.training.checkpoints import checkpoint_record
        from traffic_sign.run_management import run_lock
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.resume_fixture(root)
            original_save = train.save_checkpoint
            def stop(run, model, optimizer, state):
                result = original_save(run, model, optimizer, state)
                if state["global_step"] == 1:
                    raise KeyboardInterrupt("stop")
                return result
            with patch.object(train, "save_checkpoint", side_effect=stop):
                with self.assertRaises(KeyboardInterrupt):
                    self.run_training(root)
            parent = next((root / "outputs/runs/resnet18").iterdir())
            with run_lock(parent):
                with self.assertRaisesRegex(ContractError, "占用"):
                    self.run_training(root, resume=parent)
            directory, _ = checkpoint_record(parent)
            with (directory / "last.pdparams").open("ab") as stream:
                stream.write(b"corrupt")
            with self.assertRaisesRegex(ContractError, "哈希"):
                self.run_training(root, resume=parent)
            self.assertEqual(len(list(parent.parent.iterdir())), 1)
            self.run_training(root, resume=parent, previous=True)
            child = next(p for p in parent.parent.iterdir() if p != parent)
            self.assertEqual(json.loads((child / "run.json").read_text(encoding="utf-8"))["status"], "completed")

    def test_failed_checkpoint_publish_keeps_previous_commit(self):
        from traffic_sign.training import checkpoints
        from traffic_sign.training import train
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.resume_fixture(root)
            original_save = train.save_checkpoint
            def stop(run, model, optimizer, state):
                result = original_save(run, model, optimizer, state)
                if state["global_step"] == 1:
                    raise KeyboardInterrupt("stop")
                return result
            with patch.object(train, "save_checkpoint", side_effect=stop):
                with self.assertRaises(KeyboardInterrupt):
                    self.run_training(root)
            parent = next((root / "outputs/runs/resnet18").iterdir())
            before = (parent / "checkpoints/latest.json").read_bytes()
            state, _ = checkpoints.load_checkpoint(parent)
            config = json.loads((parent / "config.resolved.json").read_text(encoding="utf-8"))
            model = build_model(config)
            optimizer = build_optimizer(config, model)
            with patch.object(checkpoints, "write_json", side_effect=OSError("simulated disk failure")):
                with self.assertRaises(OSError):
                    checkpoints.save_checkpoint(parent, model, optimizer, state)
            self.assertEqual((parent / "checkpoints/latest.json").read_bytes(), before)
            self.assertEqual(checkpoints.load_checkpoint(parent)[0]["global_step"], 1)


if __name__ == "__main__":
    unittest.main()

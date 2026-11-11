"""Protect experiment comparability and run provenance with temporary data."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_sign.config import ContractError, load_config, read_json, validate_matrix
from traffic_sign.data.manifests import COLUMNS, validate_inputs
from traffic_sign.run_management import capture_source, file_hash, prepare_run, summarize_runs, write_json


class RepositoryContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        shutil.copytree(ROOT / "configs", self.root / "configs")

    def tearDown(self):
        self.temporary.cleanup()

    def change(self, relative, mutate):
        path = self.root / relative
        value = read_json(path)
        mutate(value)
        write_json(path, value)

    def data_fixture(self):
        directory = self.root / "metadata"
        (directory / "splits").mkdir(parents=True)
        write_json(directory / "label_map.json", [
            {"class_id": i, "name_en": f"synthetic-{i}", "name_zh": f"测试-{i}"}
            for i in range(43)])
        for split in ("train", "val", "test"):
            with (directory / f"splits/{split}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=COLUMNS)
                writer.writeheader()
                for i in range(43):
                    writer.writerow({"sample_id": f"{split}-{i}", "relative_path": f"{split}/{i}.ppm",
                                     "label": i, "track_id": f"{i}:{split}",
                                     "file_sha256": hashlib.sha256(f"{split}-{i}".encode()).hexdigest()})
        write_json(directory / "dataset_summary.json", {
            "source_url": "synthetic-test-data", "acquired_at_utc": "2026-11-11T00:00:00+00:00",
            "archive_sha256": "a" * 64, "split_algorithm": "synthetic-test-only",
            "split_seed": 20261109, "counts": {k: 43 for k in ("train", "val", "test")},
            "class_counts": {k: {str(i): 1 for i in range(43)} for k in ("train", "val", "test")},
            "excluded_samples": []})

    def edit_row(self, split, mutate):
        path = self.root / f"metadata/splits/{split}.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        mutate(rows)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader(); writer.writerows(rows)

    def test_shipped_matrix_has_twelve_distinct_comparable_experiments(self):
        configs = validate_matrix(self.root)
        self.assertEqual(len(configs), 12)
        self.assertFalse(configs["E01"]["preprocess"]["augmentation"]["enabled"])
        self.assertTrue(configs["E09"]["preprocess"]["augmentation"]["enabled"])

    def test_unknown_base_or_patch_keys_are_rejected(self):
        for relative in ("configs/base.json", "configs/experiments/E03.json"):
            with self.subTest(relative=relative):
                self.change(relative, lambda c: c.update({"typo": 1}))
                with self.assertRaises(ContractError):
                    validate_matrix(self.root)
                self.change(relative, lambda c: c.pop("typo"))

    def test_invalid_type_cannot_masquerade_as_batch_size(self):
        self.change("configs/experiments/E03.json", lambda c: c["training"].update({"batch_size": True}))
        with self.assertRaises(ContractError):
            validate_matrix(self.root)

    def test_undeclared_change_is_rejected(self):
        self.change("configs/experiments/E03.json", lambda c: c["training"].update({"batch_size": 16}))
        with self.assertRaisesRegex(ContractError, "changed_factors"):
            validate_matrix(self.root)

    def test_baseline_drift_is_rejected(self):
        self.change("configs/experiments/E02.json", lambda c: c.update({"training": {"epochs": 21}}))
        with self.assertRaisesRegex(ContractError, "基线只能"):
            validate_matrix(self.root)

    def test_duplicate_tuning_is_rejected(self):
        self.change("configs/experiments/E04.json", lambda c: c["training"]["optimizer"].update({"learning_rate": 0.0003}))
        with self.assertRaisesRegex(ContractError, "重复"):
            validate_matrix(self.root)

    def test_path_escape_is_rejected(self):
        self.change("configs/base.json", lambda c: c["runtime"].update({"output_root": "../runs"}))
        with self.assertRaises(ContractError):
            validate_matrix(self.root)

    def test_missing_data_fails_before_creating_run(self):
        with self.assertRaisesRegex(ContractError, "缺少"):
            prepare_run(self.root, "E01", "tester")
        self.assertFalse((self.root / "outputs").exists())

    def test_track_leak_is_rejected(self):
        self.data_fixture()
        self.edit_row("val", lambda rows: rows[0].update({"track_id": "0:train"}))
        with self.assertRaisesRegex(ContractError, "track 泄漏"):
            validate_inputs(self.root, load_config(self.root, "E01"))

    def test_duplicate_image_across_splits_is_rejected(self):
        self.data_fixture()
        digest = hashlib.sha256(b"train-0").hexdigest()
        self.edit_row("val", lambda rows: rows[0].update({"file_sha256": digest}))
        with self.assertRaisesRegex(ContractError, "重复图片哈希"):
            validate_inputs(self.root, load_config(self.root, "E01"))

    def test_class_statistics_must_match_manifests(self):
        self.data_fixture()
        self.change("metadata/dataset_summary.json", lambda s: s["class_counts"]["val"].update({"0": 2}))
        with self.assertRaisesRegex(ContractError, "逐类统计"):
            validate_inputs(self.root, load_config(self.root, "E01"))

    def test_snapshots_are_immutable_and_runs_do_not_overwrite(self):
        self.data_fixture()
        source = {"git_commit": "test-commit", "dirty": False}
        with patch("traffic_sign.run_management.capture_source", return_value=source):
            first = prepare_run(self.root, "E01", "tester")
            second = prepare_run(self.root, "E01", "tester")
        self.assertNotEqual(first, second)
        run = read_json(first / "run.json")
        self.assertEqual(run["status"], "prepared")
        self.assertIsNone(run["started_at_utc"])
        before = file_hash(first / "inputs/train.csv")
        with (self.root / "metadata/splits/train.csv").open("a", encoding="utf-8") as stream:
            stream.write("changed-after-preparation\n")
        self.assertEqual(file_hash(first / "inputs/train.csv"), before)
        self.assertFalse((first / "summary.json").exists())
        self.assertFalse((first / "checkpoints").exists())
        output = summarize_runs(self.root)
        with output.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["status"] == "prepared" and row["val_accuracy"] == "" for row in rows))

    def test_empty_summary_contains_header_only(self):
        path = summarize_runs(self.root)
        self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 1)

    def test_source_provenance_requires_commit_and_clean_training_files(self):
        def git(*args):
            return subprocess.run(["git", "-C", str(self.root), *args], check=True,
                                  capture_output=True, encoding="utf-8").stdout.strip()

        git("init", "-b", "main")
        with self.assertRaisesRegex(ContractError, "已有提交"):
            capture_source(self.root)
        git("add", "configs")
        git("-c", "user.name=Contract Test", "-c", "user.email=test@example.invalid",
            "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
            "commit", "-m", "test fixture")
        self.assertEqual(capture_source(self.root)["git_commit"], git("rev-parse", "HEAD"))
        self.change("configs/base.json", lambda c: c["training"].update({"epochs": 21}))
        with self.assertRaisesRegex(ContractError, "未提交修改"):
            capture_source(self.root)


if __name__ == "__main__":
    unittest.main()

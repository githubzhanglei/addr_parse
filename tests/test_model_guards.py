"""Offline input and checkpoint checks. No weights, training or network required."""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
import maskfix_wrapper
import parse_hotline_spans as teacher
from prepare_gtbert_text_admin5_20260614 import ADMIN_FILES, load_admin_names
from prepare_public_data import labels_from_bieos
from runtime_resources import fresh_run_folder


class ModelGuards(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def rejected(self, script, *args):
        result = subprocess.run(
            [sys.executable, "-B", CODE / script, *args], cwd=self.root,
            env=dict(os.environ, ADDR_RESOURCES="", CUDA_VISIBLE_DEVICES=""),
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        return result.stderr

    def test_base_checkpoint(self):
        message = self.rejected("stepC_train.py", "--arm", "base", "--epochs", "0", "--out", "run")
        self.assertIn("weights with --init", message)
        self.assertFalse((self.root / "run").exists())

    def test_bounds_before_loading_weights(self):
        from pool_keys import short
        path = self.root
        (path / "example.json").write_text(json.dumps({"train": {"x": "abc"}}))
        (path / "unused").touch()
        for end, mask_end in ((4, 3), (3, 4)):
            for name, key, pos in (("labels", "labels", end), ("mask", "spans", mask_end)):
                (path / name).write_text(json.dumps({key: {short("x"): [["road", 0, pos]]}}))
            err = self.rejected("stepC_train.py", "--arm", "c2", "--payload", "example.json",
                                "--pool", "unused", "--init", "unused", "--labels", "labels",
                                "--ignore", "mask", "--out", "run")
            self.assertIn("Invalid training labels or mask", err)
            self.assertFalse((path / "run").exists())

    def test_duplicate_keys(self):
        payload = self.root / "payload.json"
        for group, field in (("eval400", "key"), ("dev", "id")):
            payload.write_text(json.dumps({group: [{field: "x", "text": "demo"}] * 2}))
            message = self.rejected("stepC_train.py", "--arm", "base", "--payload", payload, "--out", "run")
            self.assertIn("Duplicate or colliding", message)
        source = self.root / "source.jsonl"
        source.write_text('{"id":"x","text":"demo"}\n' * 2)
        message = self.rejected("parse_hotline_spans.py", "--input", source, "--roads", "roads.json",
                                "--output", "predictions.jsonl")
        self.assertIn("Duplicate teacher input", message)

    def test_outputs(self):
        folder = fresh_run_folder(self.root / "run")
        output = folder / "saved.json"
        output.write_text("{}")
        with self.assertRaises(FileExistsError):
            fresh_run_folder(folder)
        self.assertIn("empty output directory", self.rejected("stepC_train.py", "--arm", "base", "--out", folder))
        self.assertIn("new file", self.rejected("parse_hotline_spans.py", "--input", "input.jsonl",
                                               "--roads", "roads.json", "--output", output))
        self.assertEqual(output.read_text(), "{}")

    def test_public_resources(self):
        for name in ADMIN_FILES.values():
            (self.root / name).write_text("name\n示例区\n", encoding="utf-8-sig")
        self.assertEqual(load_admin_names(self.root)[0][1], {"示例区"})
        for invalid in ("wrong\n示例区\n", "name\n"):
            (self.root / ADMIN_FILES[1]).write_text(invalid, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_admin_names(self.root)
        with self.assertRaises(ValueError):
            labels_from_bieos(list("示例"), ["O"])
        self.assertEqual(teacher.road_candidates("ABC", {"", "ABC"}), {("road", 0, 3)})

    def test_offset_errors(self):
        class Unstable(ValueError):
            pass
        parser = teacher.HotlineParser.__new__(teacher.HotlineParser)
        parser.tok = None
        with patch.object(teacher, "CoordinateStabilityError", Unstable, create=True), \
                patch.object(teacher, "tokenize_with_native_offsets", create=True) as tokenize, \
                patch("sys.stderr", new_callable=io.StringIO) as log:
            tokenize.side_effect = Unstable
            self.assertEqual(parser._model_spans(["demo"]), [set()])
            self.assertEqual(parser.windows_skipped, 1)
            self.assertNotIn("demo", log.getvalue())
            tokenize.side_effect = RuntimeError
            with self.assertRaises(RuntimeError):
                parser._model_spans(["demo"])

    def test_mask_reentry(self):
        model = ModuleType("model")
        model.lebert = ModuleType("model.lebert")
        model.lebert.WordEmbeddingAdapter = type("Adapter", (), {"forward": lambda self: None})
        source = "def forward(self, socres, word_mask):\n    " + maskfix_wrapper.OLD
        with patch.dict(sys.modules, {"model": model, "model.lebert": model.lebert}), \
                patch.object(sys, "path", sys.path.copy()), \
                patch("inspect.getsource", return_value=source) as read:
            first = maskfix_wrapper.apply_patch()
            self.assertEqual(first, maskfix_wrapper.apply_patch())
            read.assert_called_once()
            self.assertIn(maskfix_wrapper.NEW, first[2])


if __name__ == "__main__":
    unittest.main()

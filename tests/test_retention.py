"""Fictional spans for reference selection, pooling and retention."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
from road_retention import summarize


class RetentionTest(unittest.TestCase):
    def setUp(self):
        a, b, c = ["road", 0, 2], ["road", 3, 5], ["road", 6, 8]
        self.gold = [{"item": "a", "gold": [a, b, c]}, {"item": "b", "gold": [a]}]
        self.orig = {"a": [a, b], "b": [a], "z": []}
        self.run = {"a": [a, c], "b": [["poi", 0, 2]], "z": []}

    def test_cli_subset_and_pooled_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            for name, obj in [("orig", {"pred": self.orig}), ("run", {"pred": self.run}),
                              ("gold", self.gold)]:
                (d / name).write_text(json.dumps(obj), encoding="utf-8")
            args = [sys.executable, "-B", str(CODE / "road_retention.py"), "gold",
                    "--original", "orig", "--pred", "1", "run", "--pred", "2", "orig"]
            raw = subprocess.check_output(args, cwd=d)
            result = json.loads(raw)
            self.assertEqual(result["original_correct"], 3)
            self.assertEqual(result["runs"]["1"]["kept"], 1)
            self.assertEqual(result["runs"]["1"]["lost"], 2)
            self.assertAlmostEqual(result["mean_percent"], 200 / 3)
            self.assertNotIn("gold", result)
            bad = subprocess.run(args + ["--pred", "1", "orig"], cwd=d, capture_output=True)
            self.assertIn(b"Duplicate training seed", bad.stderr)
        self.assertEqual(summarize(self.gold[:1], self.orig, {"1": self.run})["mean_percent"], 50)

    def test_invalid_inputs(self):
        for rows, study in [(self.gold * 2, self.run), (self.gold, {}),
                            ([{"item": "z", "gold": []}], self.run),
                            ([{"item": "a", "gold": [["road", 3, 2]]}], self.run)]:
            with self.assertRaises(ValueError):
                summarize(rows, self.orig, {"1": study})


if __name__ == "__main__":
    unittest.main()

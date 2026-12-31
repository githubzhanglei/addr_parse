"""Offline checks of calibration, scoring and teacher-file handling on invented inputs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))
from e_calibrated import calibrate, load_items, validate_scores
from evaluate import checked_spans, evaluate
from score_runs import compare, predictions


class EvaluationInputs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.road = ["road", 0, 3]

    def write(self, name, data):
        path = self.folder / name
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        return path

    def test_teacher_formats_and_orientation(self):
        refs = [{"item": "a", "gold": [self.road]}, {"item": "b", "gold": []}]
        correct = {"a": [self.road], "b": []}
        teacher = {"b": [], "a": []}
        rows = [json.dumps({"id": k, "spans": v}) for k, v in teacher.items()]
        jsonl = self.write("teacher.jsonl", "\n".join(rows))
        self.assertEqual(predictions(jsonl), teacher)
        for field in ("pred", "predictions"):
            self.assertEqual(predictions(self.write("teacher.json", {field: teacher})), teacher)
        result = subprocess.run([
            sys.executable, "-B", CODE / "score_runs.py", self.write("refs.json", refs),
            "--pred", "1234", self.write("student.json", {"predictions": correct}),
            "--teacher", jsonl, "--draws", "20"], capture_output=True, check=True)
        expected = compare(refs, {"1234": correct}, teacher, 20)
        self.assertEqual(json.loads(result.stdout), expected)
        self.assertEqual(expected["four"]["per_seed"]["1234"]["paired"]["difference"], 100)
        with self.assertRaises(ValueError):
            compare(refs, {"1234": correct}, {"a": []}, 20)

    def test_reject_ambiguous_files(self):
        for text in [
            '{"id":"a","spans":[]}' + "\n" + '{"id":"a","spans":[]}',
            '{"id":"a","id":"b","spans":[]}', '{"id":1,"spans":[]}',
            '{"id":"","spans":[]}', '{"id":"a"}', '{"id":"a","spans":[["bad",0,1]]}', ""]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                predictions(self.write("bad.jsonl", text))
        for text in ['{"pred":{"a":[],"a":[]}}', '{"pred":{},"predictions":{}}']:
            with self.assertRaises(ValueError):
                predictions(self.write("bad.json", text))
        with self.assertRaises(ValueError):
            load_items(self.write("duplicate.json", [{"key": "a", "gold": []}] * 2))
        with self.assertRaises(ValueError):
            load_items(self.write("unknown.json", [{"key": "a", "gold": [["x", 0, 1]]}]))
        with self.assertRaises(ValueError):
            compare([{"item": "a", "gold": []}] * 2, {"1234": {"a": []}})

    def test_span_bounds_and_pair_integrity(self):
        for bad in [["bad", 0, 1], ["poi", False, 1], ["room", -1, 1],
                    ["road", 2, 2], ["road", 0, 4], ["poi", 0, 1.0]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                checked_spans([bad], "abc")
        row = dict(gold=[self.road], prediction_a=[], prediction_b=[self.road])
        pair = evaluate([row], 10, 20)["paired_bootstrap"]
        self.assertEqual(pair, {"difference": 100.0, "ci95": [100.0, 100.0]})
        for field in ("gold", "prediction", "prediction_a", "prediction_b"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluate([{**row, field: [self.road, self.road]}], 10, 20)
        with self.assertRaises(ValueError):
            evaluate([{"gold": [], "prediction_a": []}], 10, 20)

    def test_four_calibration_groups(self):
        gold = [[t, i, i + 1] for i, t in enumerate(("road", "poi", "community", "roadno", "room"))]
        items = load_items(self.write("cal.json", [{"key": "cal", "gold": gold}]))
        test = load_items(self.write("test.json", [{"key": "test", "gold": gold}]))
        # A retained score may round to -3.0000. It still contributes to the fit.
        candidates = [[t, a, b, 3.0] for t, a, b in gold] + [[t, a + 5, b + 5, -3.0] for t, a, b in gold]
        scores = {"cal": candidates, "test": candidates}
        result = calibrate(scores, items, test)
        self.assertEqual(result["candidates_per_group"], {"poi": 2, "road": 2, "name_other": 4, "other": 2})
        self.assertEqual(result["all_f1"], 100.0)
        with self.assertRaises(ValueError):
            validate_scores(scores, items, items)
        with self.assertRaises(ValueError):
            validate_scores({"cal": candidates}, items, test)
        for bad in [candidates[:1] * 2, [["road", 0, 1, float("nan")]],
                    [["road", 0, 1, True]], [["unknown", 0, 1, 2.1]]]:
            with self.assertRaises(ValueError):
                validate_scores({"cal": candidates, "test": bad}, items, test)

    def test_existing_output_is_preserved(self):
        fixtures = ROOT / "examples"
        out = self.write("existing.json", "retain")
        cmd = [sys.executable, "-B", CODE / "e_calibrated.py",
               "--scores", fixtures / "fictional_scores.json",
               "--calibration", fixtures / "calibration.json",
               "--evaluate", fixtures / "evaluation.json", "--output", out]
        result = subprocess.run(cmd, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"FileExistsError", result.stderr)
        self.assertEqual(out.read_text(), "retain")


if __name__ == "__main__":
    unittest.main()

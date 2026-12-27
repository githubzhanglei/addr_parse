"""Offline release checks. Run with python tests/test_release.py."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from build_public_caches import prepare_cache, PARTS
from demo_agreement import EXAMPLES, run
from joint_labels import build
from pool_keys import read_json, short, validate
from score_runs import compare


class Distribution(unittest.TestCase):
    def test_empty_and_partial_cache(self):
        with tempfile.TemporaryDirectory() as d:
            for ds in ("cadd", "geoeta"):
                folder = Path(d) / "result" / ds / "cache"
                args = SimpleNamespace(data_path=str(folder))
                self.assertFalse(folder.exists())
                prepare_cache(args)
                self.assertTrue(folder.is_dir() and args.overwrite)
                for file in PARTS[1:]:
                    (folder / file).write_bytes(b"test")
                prepare_cache(args)
                self.assertTrue(args.overwrite)
                (folder / PARTS[0]).touch()
                prepare_cache(args)
                self.assertTrue(args.overwrite)
                (folder / PARTS[0]).write_bytes(b"test")
                prepare_cache(args)
                self.assertFalse(args.overwrite)

    def test_selection(self):
        data = read_json(EXAMPLES / "agreement_demo.json")
        result = run(data)
        self.assertEqual(result, read_json(EXAMPLES / "agreement_expected.json"))
        self.assertEqual(result["matched"]["high"]["errors"], {"road_boundary": 1})
        self.assertEqual(result["choices"]["occupied"]["high"], [])
        self.assertEqual(result["choices"]["unlisted"]["high"], [[1, 4]])
        for case in data["cases"]:
            case["gold"] = []
        self.assertEqual(result["choices"], run(data)["choices"])

    def test_windows(self):
        road = ("road", 0, 3)
        with tempfile.TemporaryDirectory() as d:
            v = build({"a": [], "b": []}, {"a": [road], "b": [road]}, {"a": [road], "b": []},
                      Path(d) / "joint", lambda _: {("a", road): 2}, seeds=())
        self.assertEqual(v["directory"], dict(added=2, shared=1, texts=2, encoded=1,
                                              encoded_texts=1, window_cells=2))

    def test_pool(self):
        def check(items, labels=None):
            return validate({"a": "", "b": ""}, [{"id": x} for x in items], labels, lambda _: None)
        self.assertEqual(check("ba", {short("a"): [], short("b"): []})["retained"], 2)
        for ids in ("a", "abc", "aab"):
            self.assertRaises(ValueError, check, ids)
        self.assertRaises(ValueError, check, "ab", {short("a"): []})
        with patch("pool_keys.short", return_value="same"):
            self.assertRaises(ValueError, check, "ab")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "dup.json"
            p.write_text('{"labels":{"k":[],"k":[]}}', encoding="utf-8")
            self.assertRaises(ValueError, read_json, p)

    def test_f1(self):
        g = [("road", 0, 3), ("town", 5, 7)]
        r = compare([{"item": "a", "gold": g}], {"1234": {"a": g[:1]}, "42": {"a": []}},
                    {"a": []}, 10)
        self.assertEqual(r["four"]["mean_f1"], 50)
        self.assertAlmostEqual(r["eleven"]["mean_f1"], 100/3)
        self.assertEqual(r["four"]["per_seed"]["1234"]["paired"]["difference"], 100)
        self.assertEqual(r["four"]["per_seed"]["42"]["resampling_seed"], 20261022)
        self.assertRaises(ValueError, compare, [{"item": "a", "gold": g}], {"1234": {}})


if __name__ == "__main__":
    unittest.main()

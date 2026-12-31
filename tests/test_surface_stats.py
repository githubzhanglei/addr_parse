"""Exact co-selection and name reuse count different things."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from selection_audit import selection, surface_stats


class SurfaceCounts(unittest.TestCase):
    def test_same_name_different_locations(self):
        rows = [
            ("甲云路/甲云路", {("road", 0, 3)}, {("road", 4, 7)}),
            ("乙云路/乙云路/丙云路", {("road", 0, 3), ("road", 4, 7), ("road", 8, 11)}, set()),
            ("乙云路/乙云路", {("road", 0, 3)}, {("road", 0, 3), ("road", 4, 7)}),
        ]
        want = dict(agreement_distinct=3, high_distinct=2,
                    agreement_only_in_shared=2, high_only_in_shared=1)
        self.assertEqual(surface_stats(iter(rows)), want)
        self.assertEqual(surface_stats(reversed(rows)), want)

    def test_kept_source_road_is_not_an_addition(self):
        base = {"k": [["road", 0, 3]]}
        args = ({"k": "甲云路"}, base, base, {"甲云路"})
        result = selection(*args, high=base)
        self.assertEqual(list(result["surface_stats"].values()), [0, 0, 0, 0])
        self.assertNotIn("surface_stats", selection(*args, gold=base))


if __name__ == "__main__":
    unittest.main()

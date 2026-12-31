"""Check score filtering, overlap resolution and calibration using synthetic spans."""
import math
from pathlib import Path
import sys
import unittest

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import decode_archive
import e_calibrated


def round4_positive(rows):
    return {
        k: [(t, a, b, r) for t, a, b, s in spans if (r := round(s, 4)) > 0]
        for k, spans in rows.items()
    }


def decode_archived(rows):
    stored = {k: [(t, a, b, round(s, 4)) for t, a, b, s in spans]
              for k, spans in rows.items()}
    return decode_archive.decode(stored)


class TestPrecision(unittest.TestCase):
    def test_final_threshold_and_strict_comparison(self):
        # Two correct out of three predictions and three gold roads give F1/2 = 2/6.
        scores = {"x": [("road", a, a + 1, 2.0) for a in (0, 2, 4)]}
        cal = {"road": (1.0, 0.0)}
        items = [{"key": "x", "gold": {("road", a, a + 1) for a in (0, 2, 6)}}]
        tau, trace = e_calibrated.fixed_point(scores, cal, items)
        self.assertTrue(trace[-1]["converged"])
        self.assertEqual(tau, 0.3333)
        tied = {"x": [("road", 1, 2, 0.0)]}
        self.assertFalse(e_calibrated.decode(tied, "x", cal, 0.5))

    def test_tiny_positive_competing_with_shorter_same_type(self):
        raw = {"k1": [("road", 0, 6, 0.00004), ("road", 1, 4, 0.25)]}
        self.assertEqual(decode_archive.decode(raw), {"k1": [("road", 0, 6)]})
        self.assertEqual(round4_positive(raw), {"k1": [("road", 1, 4, 0.25)]})
        self.assertEqual(decode_archived(raw), {"k1": [("road", 1, 4)]})

    def test_signed_zero_and_negative_scores(self):
        neg_zero = -0.0
        self.assertEqual(math.copysign(1.0, neg_zero), -1.0)
        self.assertEqual(math.copysign(1.0, round(neg_zero, 4)), -1.0)
        raw = {
            "k2": [
                ("city", 0, 3, neg_zero),
                ("city", 3, 6, 0.0),
                ("city", 6, 9, -0.00004),
                ("city", 9, 12, -0.25),
            ]
        }
        self.assertEqual(round4_positive(raw), {"k2": []})
        self.assertEqual(decode_archived(raw), {"k2": []})
        self.assertEqual(decode_archive.decode(raw), {"k2": []})

    def test_0_00006_remains_positive(self):
        raw = {
            "k3": [("town", 2, 7, 0.00006)],
            "k4": [("town", 0, 5, 0.00006), ("town", 1, 3, 0.25)],
        }
        self.assertEqual(
            round4_positive(raw),
            {
                "k3": [("town", 2, 7, 0.0001)],
                "k4": [("town", 0, 5, 0.0001), ("town", 1, 3, 0.25)],
            },
        )
        self.assertEqual(
            decode_archived(raw),
            {"k3": [("town", 2, 7)], "k4": [("town", 0, 5)]},
        )

    def test_empty_keys_preserved(self):
        raw = {
            "k_empty": [],
            "k_filtered": [
                ("prov", 0, 4, 0.00004),
                ("prov", 4, 8, -0.0),
                ("prov", 8, 12, -0.5),
            ],
            "k_keep": [("district", 1, 5, 0.00006)],
        }
        self.assertEqual(
            decode_archive.decode(raw),
            {
                "k_empty": [],
                "k_filtered": [("prov", 0, 4)],
                "k_keep": [("district", 1, 5)],
            },
        )
        self.assertEqual(
            decode_archived(raw),
            {"k_empty": [], "k_filtered": [], "k_keep": [("district", 1, 5)]},
        )


if __name__ == "__main__":
    unittest.main()

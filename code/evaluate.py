"""Exact typed character-span metrics and paired text bootstrap from user-supplied JSON."""
import argparse
import json

import numpy as np

from annot_common import TYPES, score
from pool_keys import read_json


def valid_id(key):
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Expected a nonempty string ID")
    return key


def checked_spans(rows, text=None):
    """Check typed half-open character intervals before computing any counts."""
    if not isinstance(rows, (list, tuple, set, frozenset)):
        raise ValueError("Expected a collection of typed spans")
    if text is not None and not isinstance(text, str):
        raise ValueError("Expected a string for the optional text field")
    out = set()
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError("Expected [type, start, end]")
        label, start, end = row
        if (label not in TYPES or type(start) is not int or type(end) is not int
                or not 0 <= start < end or (text is not None and end > len(text))):
            raise ValueError("Invalid mapped type or span bounds")
        span = label, start, end
        if span in out:
            raise ValueError("Duplicate typed span")
        out.add(span)
    return out


def f1(c):
    return 200 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1)


def paired_bootstrap(rows, seed=20261020, replicates=2000):
    if not rows or replicates < 1:
        raise ValueError("Need evaluation rows and a positive number of draws")
    counts = []
    for row in rows:
        text = row.get("text")
        gold = checked_spans(row.get("gold"), text)
        pair = []
        for field in ("prediction_a", "prediction_b"):
            pred = checked_spans(row.get(field), text)
            pair.append((len(gold & pred), len(pred), len(gold)))
        counts.append(pair)
    a, b = np.asarray(counts, dtype=float).transpose(1, 0, 2)
    weights = np.random.default_rng(seed).multinomial(
        len(rows), np.full(len(rows), 1 / len(rows)), size=replicates)
    delta = f1(weights @ b) - f1(weights @ a)
    return {"difference": float(f1(b.sum(0)) - f1(a.sum(0))),
            "ci95": np.percentile(delta, [2.5, 97.5]).tolist()}


def evaluate(rows, seed, draws):
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Supply a nonempty array of evaluation records")
    single = any("prediction" in r for r in rows)
    paired = any("prediction_a" in r or "prediction_b" in r for r in rows)
    if not single and not paired:
        raise ValueError("Supply prediction or both prediction_a and prediction_b")
    out = {}
    if single:
        out = score([(checked_spans(r.get("gold"), r.get("text")),
                      checked_spans(r.get("prediction"), r.get("text"))) for r in rows])
    if paired:
        out["paired_bootstrap"] = paired_bootstrap(rows, seed, draws)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--seed", type=int, default=20261020, help="Paired text resampling seed (B minus A)")
    ap.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args()
    if args.draws < 1:
        ap.error("Draws must be positive")
    print(json.dumps(evaluate(read_json(args.input), args.seed, args.draws), allow_nan=False))


if __name__ == "__main__":
    main()

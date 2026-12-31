"""Summarize exact road retention over a reference subset, without needing text."""
import argparse
import json
from pathlib import Path

from evaluate import checked_spans, valid_id
from pool_keys import read_json
from score_runs import predictions


def roads(spans):
    return {span for span in checked_spans(spans) if span[0] == "road"}


def summarize(rows, original, runs):
    if not isinstance(rows, list) or not rows or not runs:
        raise ValueError("Supply a nonempty reference subset and at least one run")
    seen = set()
    total = 0
    kept = dict.fromkeys(runs, 0)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected an annotation record")
        key = valid_id(row.get("item"))
        if key in seen:
            raise ValueError("Duplicate reference item")
        seen.add(key)
        if key not in original or any(key not in run for run in runs.values()):
            raise ValueError("Missing evaluation item")
        correct = roads(row.get("gold")) & roads(original[key])
        total += len(correct)
        for seed, run in runs.items():
            kept[seed] += len(correct & roads(run[key]))
    if not total:
        raise ValueError("Retention is undefined without a correct original road")
    return {
        "items": len(seen),
        "original_correct": total,
        "runs": {seed: {"kept": k, "lost": total - k, "percent": 100 * k / total}
                 for seed, k in kept.items()},
        "mean_percent": 100 * sum(kept.values()) / (len(kept) * total),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Array of item/gold records for one subset")
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--pred", nargs=2, action="append", required=True, metavar=("SEED", "FILE"))
    args = parser.parse_args()
    if len(dict(args.pred)) != len(args.pred):
        parser.error("Duplicate training seed")
    runs = {s: predictions(path) for s, path in args.pred}
    result = summarize(read_json(args.reference), predictions(args.original), runs)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

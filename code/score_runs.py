"""Micro-F1 per trained model and mean over models, optionally against a fixed teacher."""
import argparse
import json
from pathlib import Path
from statistics import mean

from evaluate import checked_spans, paired_bootstrap, valid_id
from pool_keys import read_json
from span_counts import FOUR, TYPES


def compare(gold, runs, baseline=None, draws=2000):
    if not isinstance(gold, list) or not gold or not runs or draws < 1:
        raise ValueError("Supply references, predictions and a positive draw count")
    truth = {}
    for row in gold:
        if not isinstance(row, dict):
            raise ValueError("Expected an annotation record")
        key = valid_id(row.get("item"))
        if key in truth:
            raise ValueError("Duplicate evaluation item")
        text = row.get("text")
        truth[key] = checked_spans(row.get("gold"), text), text
    for pred in [*runs.values(), *([baseline] if baseline is not None else [])]:
        if not isinstance(pred, dict) or not truth.keys() <= pred.keys():
            raise ValueError("Missing evaluation items")

    seeds = {"1234": 20261020, "2025": 20261021, "42": 20261022}
    result = {}
    for label, types in (("four", FOUR), ("eleven", TYPES)):
        def keep(xs):
            return {x for x in xs if x[0] in types}

        per = {}
        for seed, pred in runs.items():
            tp = n_pred = n_gold = 0
            pairs = []
            for key, (reference, text) in truth.items():
                g = keep(reference)
                p = keep(checked_spans(pred[key], text))
                tp += len(p & g)
                n_gold += len(g)
                n_pred += len(p)
                if baseline is not None and label == "four":
                    teacher = keep(checked_spans(baseline[key], text))
                    pairs.append(dict(gold=g, prediction_a=teacher, prediction_b=p))
            row = dict(f1=200 * tp / max(1, n_pred + n_gold), tp=tp, pred=n_pred, gold=n_gold)
            if pairs:
                if seed not in seeds:
                    raise ValueError("Teacher comparison requires a protocol seed")
                row.update(resampling_seed=seeds[seed], paired=paired_bootstrap(pairs, seeds[seed], draws))
            per[seed] = row
        result[label] = dict(per_seed=per, mean_f1=mean(v["f1"] for v in per.values()))
    return result


def _unique_fields(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Duplicate field in a prediction record")
    return row


def predictions(path):
    """Read decoder JSON or the teacher's one-object-per-line JSONL output."""
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        data = {}
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line, object_pairs_hook=_unique_fields)
                if not isinstance(row, dict) or "spans" not in row:
                    raise ValueError("Expected a JSONL record with id and spans")
                key = valid_id(row.get("id"))
                if key in data:
                    raise ValueError("Duplicate ID in prediction records")
                data[key] = row["spans"]
    else:
        obj = read_json(path)
        if not isinstance(obj, dict) or ("pred" in obj) == ("predictions" in obj):
            raise ValueError("Expected one JSON field named pred or predictions")
        data = obj["pred"] if "pred" in obj else obj["predictions"]
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected predictions keyed by nonempty evaluation IDs")
    for key, rows in data.items():
        valid_id(key)
        checked_spans(rows)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path)
    parser.add_argument("--pred", nargs=2, action="append", required=True, metavar=("SEED", "JSON"))
    parser.add_argument("--teacher", type=Path,
                        help="Fixed teacher JSON (pred or predictions) or .jsonl (id and spans per line)")
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    runs = {seed: predictions(p) for seed, p in args.pred}
    if len(runs) != len(args.pred):
        parser.error("Duplicate training seed")
    baseline = predictions(args.teacher) if args.teacher else None
    print(json.dumps(compare(read_json(args.gold), runs, baseline, args.draws), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

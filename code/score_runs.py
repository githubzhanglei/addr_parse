"""Micro-F1 per trained model and mean over models, optionally against a fixed teacher."""
import argparse
import json
from statistics import mean
from pathlib import Path

from evaluate import paired_bootstrap
from pool_keys import read_json
from span_counts import FOUR, TYPES, spans


def compare(gold, runs, baseline=None, draws=2000):
    truth = {x["item"]: spans(x["gold"]) for x in gold}
    if not truth or len(truth) != len(gold) or not runs or draws < 1:
        raise ValueError("Supply unique references, predictions and a positive draw count")
    if not all(truth.keys() <= p.keys() for p in [*runs.values(), *([baseline] if baseline is not None else [])]):
        raise ValueError("Missing evaluation items")
    seeds = {"1234": 20261020, "2025": 20261021, "42": 20261022}
    result = {}
    for label, types in (("four", FOUR), ("eleven", TYPES)):
        def keep(xs):
            return sorted(x for x in spans(xs) if x[0] in types)
        per = {}
        for seed, pred in runs.items():
            tp = n_pred = n_gold = 0
            pairs = []
            for key in truth:
                g, p = keep(truth[key]), keep(pred[key])
                tp += len(set(p) & set(g))
                n_gold += len(g)
                n_pred += len(p)
                if baseline is not None and label == "four":
                    pairs.append(dict(gold=g, prediction_a=keep(baseline[key]), prediction_b=p))
            row = dict(f1=200 * tp / max(1, n_pred + n_gold), tp=tp, pred=n_pred, gold=n_gold)
            if pairs:
                if seed not in seeds:
                    raise ValueError("Teacher comparison requires a protocol seed")
                row.update(resampling_seed=seeds[seed], paired=paired_bootstrap(pairs, seeds[seed], draws))
            per[seed] = row
        result[label] = dict(per_seed=per, mean_f1=mean(v["f1"] for v in per.values()))
    return result


def predictions(path):
    data = read_json(path)
    # Standard decoders emit "pred". The calibrated decoder emits "predictions".
    return data["pred"] if "pred" in data else data["predictions"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path)
    parser.add_argument("--pred", nargs=2, action="append", required=True, metavar=("SEED", "JSON"))
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    runs = {seed: predictions(p) for seed, p in args.pred}
    if len(runs) != len(args.pred):
        parser.error("Duplicate training seed")
    baseline = predictions(args.teacher) if args.teacher else None
    print(json.dumps(compare(read_json(args.gold), runs, baseline, args.draws), indent=2))


if __name__ == "__main__":
    main()

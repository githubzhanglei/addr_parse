"""Convert local mapped gold spans and decoded predictions into paired counts."""
import argparse
import csv
import json
from pathlib import Path

from annot_common import TYPES

FOUR = ("road", "poi", "community", "roadno")
FIELDS = "item stratum cluster near system seed type tp pred gold".split()


def spans(rows):
    out = set()
    for t, a, b in rows:
        if t not in TYPES or not (isinstance(a, int) and isinstance(b, int) and 0 <= a < b):
            raise ValueError("Expected mapped types and nonempty half-open integer spans")
        out.add((t, a, b))
    return out


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def convert(gold, forecasts):
    truth = {x["item"]: x for x in gold}
    if not truth or len(truth) != len(gold):
        raise ValueError("Gold items must be unique and nonempty")
    for (system, seed), predictions in forecasts.items():
        if predictions.keys() != truth.keys():
            raise ValueError("Each prediction file must cover exactly the gold items")
        for k, item in truth.items():
            g, p = spans(item["gold"]), spans(predictions[k])
            for t in FOUR:
                a = {x for x in g if x[0] == t}
                b = {x for x in p if x[0] == t}
                yield (k, item["stratum"], item["cluster"], item["near"],
                       system, seed, t, len(a & b), len(b), len(a))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pred", nargs=3, action="append", required=True,
                        metavar=("SYSTEM", "SEED", "PREDICTION_JSON"))
    parser.add_argument("--subset",action="store_true",help="Restrict prediction files to the supplied annotation subset")
    args = parser.parse_args()
    forecasts = {}
    for system, seed, file in args.pred:
        if (system, seed) in forecasts:
            raise ValueError("Duplicate system and seed")
        forecasts[system, seed] = read(Path(file))["pred"]
    gold = read(args.gold)
    if args.subset:
        forecasts = {key:{r["item"]:pred[r["item"]] for r in gold} for key,pred in forecasts.items()}
    rows = list(convert(gold, forecasts))
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows(rows)


if __name__ == "__main__":
    main()

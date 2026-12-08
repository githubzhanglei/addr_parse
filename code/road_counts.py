"""Count exact road hits per local name, model and seed for restricted local analysis."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("annotated", type=Path)
    p.add_argument("roads", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pred", nargs=3, action="append", required=True, metavar=("SYSTEM","SEED","JSON"))
    args = p.parse_args()
    rows = read(args.annotated)
    directory = {n for n in read(args.roads)["roads"] if len(n) >= 3}
    groups = {"listed": defaultdict(list), "unlisted": defaultdict(list)}
    keys = {r["item"] for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate items")
    for r in rows:
        for t, a, b in r["gold"]:
            if t != "road":
                continue
            if not 0 <= a < b <= len(r["text"]):
                raise ValueError("Invalid span")
            n = r["text"][a:b]
            groups["listed" if n in directory else "unlisted"][n].append((r["item"], [t,a,b]))
    systems = {(m,s): read(path)["pred"] for m,s,path in args.pred}
    if len(systems) != len(args.pred) or any(r.keys() != keys for r in systems.values()):
        raise ValueError("Expect one complete prediction file per system and seed")
    args.output.mkdir(parents=True, exist_ok=True)
    for subset, names in groups.items():
        if not names:
            continue
        with (args.output / (subset + ".csv")).open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["name","system","seed","hits","total"])
            for i, name in enumerate(sorted(names)):
                occ = names[name]
                for (m,s), predictions in systems.items():
                    hits = sum(span in predictions[k] for k,span in occ)
                    writer.writerow([str(i).zfill(8),m,s,hits,len(occ)])


if __name__ == "__main__":
    main()

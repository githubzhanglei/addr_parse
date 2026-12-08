"""Build matched training labels or add the same road matches to student predictions."""
import argparse
import hashlib
import json
from pathlib import Path

from annot_common import TYPES
from parse_hotline_spans import fill, road_candidates


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f)
        f.write("\n")


def keyed(rows, key, value):
    out = {}
    for row in rows:
        k = row[key]
        if not isinstance(k, str) or not k or k in out:
            raise ValueError("Expected distinct nonempty string identifiers")
        out[k] = row[value]
    return out


def complete(text, spans, roads):
    for t, a, b in spans:
        if t not in TYPES or not 0 <= a < b <= len(text):
            raise ValueError("Invalid type or span boundary")
    return sorted(fill(set(map(tuple, spans)), road_candidates(text, roads)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["labels", "lookup"])
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--roads", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    roads = {r for r in read(args.roads)["roads"] if len(r) >= 3}
    payload = read(args.payload)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.mode == "labels":
        texts = payload["train"]
        rows = (json.loads(s) for s in args.predictions.read_text(encoding="utf-8").splitlines() if s.strip())
        base = keyed(rows, "id", "spans")
        if base.keys() != texts.keys():
            raise ValueError("Supply source predictions for every training item exactly once")
        short = {k: hashlib.sha1(k.encode()).hexdigest()[:10] for k in texts}
        if len(set(short.values())) != len(texts):
            raise ValueError("Short ID collision")
        filled = {short[k]: complete(texts[k], base[k], roads) for k in texts}
        write(args.out / "P.json", {"labels": {short[k]: base[k] for k in texts}})
        write(args.out / "PK.json", {"labels": filled})
    else:
        texts = keyed(payload["eval400"], "key", "text")
        pred = read(args.predictions)["pred"]
        if pred.keys() != texts.keys():
            raise ValueError("Predictions must cover the evaluation texts exactly")
        write(args.out / "lookup.json", {"pred": {k: complete(texts[k], pred[k], roads) for k in texts}})


if __name__ == "__main__":
    main()

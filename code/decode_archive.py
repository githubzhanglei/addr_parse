"""Decode archived window-merged score exports at the default threshold."""
import argparse
import json
from pathlib import Path

from annot_common import TYPES, to_annotation


def decode(rows):
    mapping = {t: t for t in TYPES}
    return {k: sorted(to_annotation({(t, a, b) for t, a, b, s in spans if s > 0}, mapping))
            for k, spans in rows.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    pred = decode(json.loads(args.scores.read_text(encoding="utf-8")))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump({"pred": pred}, f)

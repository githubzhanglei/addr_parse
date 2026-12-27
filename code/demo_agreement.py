"""Offline comparison of proposed road labels. All examples are invented."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_additions import check
from decode_archive import decode
from high_score import select
from joint_labels import build
from matched_lookup import complete, keyed, read
from road_errors import count_errors

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def run(data):
    roads = {x for x in data["roads"] if len(x) >= 3}
    rows = data["cases"]
    texts = keyed(rows, "id", "text")
    keys = {i: hashlib.sha1(i.encode()).hexdigest()[:10] for i in texts}
    if len(set(keys.values())) != len(keys):
        raise ValueError("Short ID collision")
    src = {keys[r["id"]]: r["source"] for r in rows}
    scores = {keys[r["id"]]: r["scores"] for r in rows}
    listed = {k: complete(texts[i], src[k], roads) for i, k in keys.items()}
    with TemporaryDirectory() as folder:
        out = Path(folder) / "joint"
        info = build(src, listed, decode(scores), out, seeds=())
        agreed = read(out / "agreement.json")["labels"]
        model = read(out / "model.json")["labels"]
    high, meta = select(src, scores, count=info["agreement"]["added"])

    def additions(labels, k):
        base = set(map(tuple, src[k]))
        after = set(map(tuple, labels[k]))
        if not base <= after:
            raise ValueError("A source label was dropped")
        return [[a, b] for t, a, b in sorted(after - base) if t == "road"]

    choices = {i: {name: additions(y, k) for name, y in
                   [("list", listed), ("parser", model), ("agreement", agreed), ("high", high)]}
               for i, k in keys.items()}
    # References enter only after both sets of labels have been constructed.
    refs = [dict(item=keys[r["id"]], text=r["text"], gold=r["gold"]) for r in rows]
    audit = check(refs, src, scores, roads, meta["last"])
    if audit["agreement"]["n"] != meta["added"]:
        raise ValueError("Direct agreement and training labels differ in size")
    return dict(choices=choices, source_retained=sum(map(len, src.values())),
                agreement=audit["agreement"], matched=audit["matched"],
                errors={n: count_errors(refs, y) for n, y in
                        [("agreement", agreed), ("high", high)]})


if __name__ == "__main__":
    result = run(read(EXAMPLES / "agreement_demo.json"))
    if result != read(EXAMPLES / "agreement_expected.json"):
        raise SystemExit("Output differs from examples/agreement_expected.json")
    print(json.dumps(result, indent=2))
    print("AGREEMENT_DEMO_OK (synthetic labels only)")

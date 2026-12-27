"""Check pool coverage without exposing keys, text or labels in the log."""
import hashlib
import json
from pathlib import Path


def read_json(path):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError(f"Duplicate JSON keys: {len(pairs) - len(obj)} in one object")
        return obj
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def short(value):
    return hashlib.sha1(value.encode()).hexdigest()[:10]


def validate(train, items, labels=None, report=print):
    ids = [x["id"] for x in items]
    if not train or any(not isinstance(x, str) or not x for x in [*ids, *train]):
        raise ValueError("Expected nonempty string keys and a nonempty training pool")
    pool, expected = set(ids), set(train)
    keys = {short(x) for x in expected}
    supplied = keys if labels is None else set(labels)
    stats = dict(input=len(items), train=len(train), retained=len(expected & pool),
                 duplicates=len(ids)-len(pool), missing=len(expected-pool), extra=len(pool-expected),
                 collisions=len(expected)-len(keys), missing_labels=len(keys-supplied),
                 extra_labels=len(supplied-keys))
    report("Pool coverage: " + json.dumps(stats, sort_keys=True))
    if any(stats[k] for k in ("duplicates", "missing", "extra", "collisions", "missing_labels", "extra_labels")):
        raise ValueError("Pool coverage mismatch. Provide matching inputs for the intended split.")
    return stats

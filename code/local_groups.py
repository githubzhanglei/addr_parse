"""Derive local overlap flags and shared-name components from mapped annotations."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import unicodedata


def grams(text):
    text = re.sub(r"\s\s+", " ", text)
    return {text[i:i+3] for i in range(len(text)-2)}


def normalize(t):
    return "".join(unicodedata.normalize("NFKC",t).casefold().split())


def enrich(pool, rows, include_fold=False):
    pool=list(pool)
    folded=set(map(normalize,pool)) if include_fold else set()
    index = defaultdict(list)
    sizes = []
    for i, text in enumerate(pool):
        g = grams(text)
        sizes.append(len(g))
        for term in g:
            index[term].append(i)
    parent = {r["item"]: r["item"] for r in rows}
    if len(parent) != len(rows) or not sizes:
        raise ValueError("Expected unique items and a nonempty training pool")

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    seen, out = {}, []
    for r in rows:
        k, text = r["item"], r["text"]
        g = grams(text)
        hits = Counter(i for term in g for i in index.get(term, ()))
        near = any(5 * n >= 4 * (len(g) + sizes[i] - n) for i, n in hits.items())
        for t, a, b in r["gold"]:
            if not 0 <= a < b <= len(text):
                raise ValueError("Invalid span endpoints")
            if t in ("road", "poi", "community"):
                x, y = sorted((root(k), root(seen.setdefault(text[a:b], k))))
                parent[y] = x
        out.append(dict(item=k, stratum=r["stratum"], gold=r["gold"], near=int(near or normalize(text) in folded)))
    return [dict(r, cluster=root(r["item"])) for r in out]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("payload", type=Path)
    p.add_argument("annotated", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--include-fold", action="store_true", help="Also flag exact matches after NFKC, case folding and whitespace removal")
    p.add_argument("--exclude", action="store_true", help="Remove flagged rows and rebuild name groups")
    args = p.parse_args()
    pool = json.loads(args.payload.read_text(encoding="utf-8"))["train"].values()
    rows = json.loads(args.annotated.read_text(encoding="utf-8"))
    grouped = enrich(pool, rows, args.include_fold)
    if args.exclude:
        kept = {r["item"] for r in grouped if not r["near"]}
        grouped = enrich(pool,[r for r in rows if r["item"] in kept],args.include_fold)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(grouped, f)

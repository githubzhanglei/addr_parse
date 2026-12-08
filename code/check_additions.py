"""Compare additions on annotated evaluation texts. Never generates training labels."""
import argparse
from collections import Counter
import json
from pathlib import Path

from decode_archive import decode
from direct_agreement import combine
from high_score import rank
from matched_lookup import keyed, read
from road_errors import kind
from span_counts import spans


def check(rows, source, scores, roads, cutoff):
    texts = keyed(rows, 'item', 'text')
    gold = {r['item']: spans(r['gold']) for r in rows}
    src = {k: source[k] for k in texts}
    ss = {k: scores[k] for k in texts}
    m = decode(ss)
    agreed = {(k, tuple(x)) for k in texts for x in combine(texts[k], src[k], m[k], roads)
              if tuple(x) not in spans(src[k])}
    candidates = rank(src, ss)
    pool = {(k, x) for k, x, _ in candidates}
    if not agreed <= pool:
        raise ValueError("Agreement additions outside parser candidate set")
    def describe(items):
        wrong = Counter(kind(x, gold[k]) for k, x in items if x not in gold[k])
        return dict(n=len(items), correct=len(items)-sum(wrong.values()), errors=dict(wrong))
    def compare(high):
        return dict(high=describe(high), both=describe(high & agreed),
                    agreement_only=describe(agreed-high), high_only=describe(high-agreed))
    return dict(pool=describe(pool), agreement=describe(agreed),
                matched=compare({(k,x) for k,x,_ in candidates[:len(agreed)]}),
                fixed=compare({(k,x) for k,x,v in candidates if v >= cutoff}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('annotated', 'source', 'scores', 'roads'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--cutoff', type=float, required=True)
    a = p.parse_args()
    source = keyed([json.loads(s) for s in a.source.read_text(encoding='utf8').splitlines()
                    if s.strip()], 'id', 'spans')
    print(json.dumps(check(read(a.annotated), source, read(a.scores),
                           {x for x in read(a.roads)['roads'] if len(x) >= 3}, a.cutoff), indent=2))


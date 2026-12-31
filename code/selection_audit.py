"""Aggregate diagnostics for road selection and paired student error counts."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from matched_lookup import complete, keyed, read
from parse_hotline_spans import fill
from road_errors import kind
from span_counts import spans


def candidates(text, source, model, roads):
    base, decoded = spans(source), spans(model)
    if any(j > len(text) for _, i, j in base | decoded):
        raise ValueError("Span exceeds text length")
    pool = fill(base, [x for x in decoded if x[0] == 'road']) - base
    literal = {x for x in pool if text[x[1]:x[2]] in roads}
    agreed = pool.intersection(complete(text, base, roads))
    return pool, literal, agreed


def surface_stats(rows):
    """Count exact surface strings and mentions. Intersect spans within each report."""
    a_names, h_names, shared = set(), set(), set()
    a_only, h_only = Counter(), Counter()
    for text, a, h in rows:
        a_names.update(text[s:e] for _, s, e in a)
        h_names.update(text[s:e] for _, s, e in h)
        shared.update(text[s:e] for _, s, e in a & h)
        a_only.update(text[s:e] for _, s, e in a - h)
        h_only.update(text[s:e] for _, s, e in h - a)
    return {
        "agreement_distinct": len(a_names),
        "high_distinct": len(h_names),
        "agreement_only_in_shared": sum(a_only[k] for k in shared),
        "high_only_in_shared": sum(h_only[k] for k in shared),
    }


def selection(texts, source, model, roads, *, gold=None, high=None):
    if not texts or (gold is None) == (high is None):
        raise ValueError("Supply either evaluation references or training High score labels")
    if high is not None and any(d.keys() != texts.keys() for d in (source, model, high)):
        raise ValueError("Training keys differ")
    names = ('eligible', 'literal_membership', 'agreement')
    n, hits = [0]*3, [0]*3
    only = listed = nhigh = 0
    surface_rows = []
    for k, text in texts.items():
        groups = candidates(text, source[k], model[k], roads)
        truth = spans(gold[k]) if gold is not None else set()
        for i, group in enumerate(groups):
            n[i] += len(group)
            hits[i] += len(group & truth)
        if high is not None:
            base, completed = spans(source[k]), spans(high[k])
            added = completed - base
            if not base <= completed or not added <= groups[0]:
                raise ValueError("Unexpected High score labels")
            extra = added - groups[2]
            if added or groups[2]:
                surface_rows.append((text, groups[2], added))
            nhigh += len(added)
            only += len(extra)
            listed += len(extra & groups[1])
    out = dict(order=list(names), n=n)
    if gold is not None:
        out['hit'] = hits
    else:
        if nhigh != n[2]:
            raise ValueError("High score and agreement budgets differ")
        out['high_only'] = dict(n=only, literal=listed)
        out['surface_stats'] = surface_stats(surface_rows)
    return out


def errors(gold, prediction):
    ref = {x for x in gold if x[0] == 'road'}
    pred = {x for x in spans(prediction) if x[0] == 'road'}
    fp = pred - ref
    return [sum(kind(x, gold) == 'road_boundary' for x in fp),
            len(fp), len(ref - pred), len(ref & pred)]


def paired(rows, pairs):
    groups = keyed(rows, 'item', 'stratum')
    if not groups or not pairs:
        raise ValueError("Need references and paired predictions")
    truth = keyed(rows, 'item', 'gold')
    keys = sorted(groups)
    x = np.array([[[errors(spans(truth[k]), pred[k]) for pred in pair]
                   for pair in pairs] for k in keys])
    totals = x.sum(axis=0).mean(axis=0)
    diff = x[:, :, 0].mean(axis=1) - x[:, :, 1].mean(axis=1)
    strata = np.array([groups[k] for k in keys])
    rng = np.random.default_rng(20261207)
    draws = np.zeros((2000, len(keys)))
    for group in sorted(set(strata)):
        idx = np.flatnonzero(strata == group)
        size = len(idx)
        draws[:, idx] = rng.multinomial(size, np.full(size, 1/size), size=len(draws))
    return dict(order=['boundary FP', 'all road FP', 'road FN', 'road TP'],
                n=len(keys), seeds=len(pairs), draws=len(draws), joint=totals[0].tolist(),
                high=totals[1].tolist(), delta=diff.sum(axis=0).tolist(),
                paired95=np.percentile(draws @ diff, [2.5, 97.5], axis=0).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    train = sub.add_parser('train')
    train.add_argument('payload', type=Path)
    ev = sub.add_parser('eval')
    ev.add_argument('annotated', type=Path)
    for cmd in (train, ev):
        for arg in ('source', 'model', 'roads'):
            cmd.add_argument(arg, type=Path)
    train.add_argument('high', type=Path)
    counts = sub.add_parser('counts')
    counts.add_argument('annotated', type=Path)
    counts.add_argument('--pair', action='append', nargs=2, type=Path, required=True,
                        metavar=('AGREEMENT', 'HIGH'))
    a = p.parse_args()
    if a.mode == 'counts':
        if len({f.resolve() for pair in a.pair for f in pair}) != 2*len(a.pair):
            p.error('Repeated prediction file')
        result = paired(read(a.annotated), [[read(f)['pred'] for f in pair] for pair in a.pair])
    else:
        roads = {s for s in read(a.roads)['roads'] if len(s) >= 3}
        if a.mode == 'train':
            raw = read(a.payload)['train']
            texts = {hashlib.sha1(k.encode()).hexdigest()[:10]: v for k, v in raw.items()}
            if len(texts) != len(raw):
                p.error('Short ID collision')
            result = selection(texts, read(a.source)['labels'], read(a.model)['labels'],
                               roads, high=read(a.high)['labels'])
        else:
            rows = read(a.annotated)
            source = keyed([json.loads(s) for s in a.source.read_text(encoding='utf8').splitlines()
                            if s.strip()], 'id', 'spans')
            result = selection(keyed(rows, 'item', 'text'), source, read(a.model)['pred'],
                               roads, gold=keyed(rows, 'item', 'gold'))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

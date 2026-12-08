"""Partition false road predictions using one reference at a time."""
import argparse
from collections import Counter
import json
from pathlib import Path
from span_counts import read, spans, FOUR


def kind(road, gold):
    _, i, j = road
    overlaps = [(t, a, b) for t, a, b in gold if i < b and j > a]
    if any((a, b) == (i, j) for t, a, b in overlaps):
        return 'wrong_type_exact'
    if any(t == 'road' for t, a, b in overlaps):
        return 'road_boundary'
    if any(t == 'poi' for t, a, b in overlaps):
        return 'poi_overlap'
    return 'other_overlap' if overlaps else 'no_overlap'


def count_errors(rows, predictions):
    gold = {r['item']: spans(r['gold']) for r in rows}
    if not gold or len(gold) != len(rows) or not gold.keys() <= predictions.keys():
        raise ValueError("Need unique gold items and corresponding predictions")
    counts = Counter(dict.fromkeys(['wrong_type_exact', 'road_boundary', 'poi_overlap',
                                    'other_overlap', 'no_overlap'], 0))
    for key, g in gold.items():
        p = spans(predictions[key])
        for label, types in [('four', FOUR), ('road', ('road',))]:
            gg = {x for x in g if x[0] in types}
            pp = {x for x in p if x[0] in types}
            counts[label + '_tp'] += len(gg & pp)
            counts[label + '_fp'] += len(pp - gg)
            counts[label + '_fn'] += len(gg - pp)
        counts.update(kind(r, g) for r in p - g if r[0] == 'road')
    return dict(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('gold', type=Path)
    p.add_argument('predictions', type=Path, nargs='+', help='One decoded file per seed')
    a = p.parse_args()
    rows = read(a.gold)
    if len(set(a.predictions)) != len(a.predictions):
        p.error('Duplicate prediction files')
    counts = [count_errors(rows, read(path)['pred']) for path in a.predictions]
    means = {k: sum(c[k] for c in counts) / len(counts) for k in counts[0]}
    print(json.dumps(dict(per_file=counts, mean=means), indent=2))


if __name__ == '__main__':
    main()


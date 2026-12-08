"""Rank the frozen parser's non-overlapping road additions by stored span score."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from decode_archive import decode
from joint_labels import dump, encoded_counts
from span_counts import read, spans


def rank(source, scores):
    if not source or source.keys() != scores.keys():
        raise ValueError("Expected the same nonempty item set")
    merged = {}
    for key, rows in scores.items():
        by_span = {}
        for t, i, j, value in rows:
            if not math.isfinite(value):
                raise ValueError("Nonfinite model score")
            spans([(t, i, j)])
            pair = t, i, j
            by_span[pair] = max(by_span.get(pair, -math.inf), value)
        merged[key] = [[*x, round(v, 4)] for x, v in by_span.items()]
    # Decode all types before filtering to roads. A high score alone
    # cannot restore a road suppressed by a longer overlapping entity.
    decoded = decode(merged)
    rows = []
    for k, labels in source.items():
        base = spans(labels)
        values = {(t, i, j): v for t, i, j, v in merged[k]}
        for t, i, j in decoded[k]:
            if t == 'road' and all(j <= a or i >= b for _, a, b in base):
                rows.append((k, (t, i, j), values[t, i, j]))
    return sorted(rows, key=lambda r: (-r[2], r[0], r[1][1], r[1][2]))


def select(source, scores, *, count=None, cutoff=None):
    ranking = rank(source, scores)
    if (count is None) == (cutoff is None):
        raise ValueError("Specify either count or cutoff")
    if count is not None:
        if not 0 <= count <= len(ranking):
            raise ValueError("Count outside candidate pool")
        chosen = ranking[:count]
    else:
        if not math.isfinite(cutoff):
            raise ValueError("Nonfinite cutoff")
        chosen = [r for r in ranking if r[2] >= cutoff]
    labels = {k: spans(v) for k, v in source.items()}
    for k, span, _ in chosen:
        labels[k].add(span)
    stats = dict(pool=len(ranking), added=len(chosen), texts=len({r[0] for r in chosen}),
                 last=chosen[-1][2] if chosen else None,
                 next=ranking[len(chosen)][2] if len(chosen) < len(ranking) else None)
    return {k: sorted(v) for k, v in labels.items()}, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'scores', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--count', type=int)
    choice.add_argument('--cutoff', type=float)
    parser.add_argument('--payload', type=Path, help='Check the selected training spans against the tokenizer')
    a = parser.parse_args()
    source = read(a.source)['labels']
    labels, stats = select(source, read(a.scores), count=a.count, cutoff=a.cutoff)
    if a.payload:
        train = read(a.payload)['train']
        if len(train) != len(source) or {hashlib.sha1(k.encode()).hexdigest()[:10] for k in train} != source.keys():
            raise ValueError("Training payload keys differ")
        extra = {k: set(v) - spans(source[k]) for k, v in labels.items()}
        cells = encoded_counts(train, extra)
        if len(cells) != stats['added']:
            raise ValueError("Some selected additions cannot be encoded. The study had none.")
        stats['window_cells'] = sum(cells.values())
    dump(a.output, dict(labels=labels))
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()


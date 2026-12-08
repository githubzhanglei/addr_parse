"""Recompute four-type F1 differences after removing each name group in turn."""
import argparse, csv, json
import numpy as np
from paired_sensitivity import read_rows, f1


def omit(data, target, comparator):
    systems, _, metadata, counts = data
    groups, inv, sizes = np.unique([x[1] for x in metadata], return_inverse=True, return_counts=True)
    if len(groups) < 2 or target == comparator:
        raise ValueError("Need multiple groups and two distinct systems")
    x = counts[:, [systems.index(target), systems.index(comparator)]].sum(axis=3)
    per_group = np.zeros((len(groups),) + x.shape[1:])
    np.add.at(per_group, inv.reshape(-1), x)
    scores = f1(x.sum(axis=0) - per_group)
    diff = scores[:, 0] - scores[:, 1]
    i = sizes.argmax()
    return dict(groups=len(groups), largest=int(sizes[i]), omit_largest=float(diff[i]),
                minimum=float(diff.min()), maximum=float(diff.max()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv')
    p.add_argument('target')
    p.add_argument('comparator')
    a = p.parse_args()
    with open(a.csv, encoding='utf-8-sig', newline='') as stream:
        print(json.dumps(omit(read_rows(csv.DictReader(stream)), a.target, a.comparator), indent=2))


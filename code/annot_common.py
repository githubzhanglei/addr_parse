# -*- coding: utf-8 -*-
"""Light helpers shared by the evaluation stages (no data access): model-type mapping to the 11 annotation
types (same rules as the pre-labels), and scoring against the human labels."""
from collections import defaultdict

TYPES = ("prov", "city", "district", "town", "community", "road", "roadno", "poi", "houseno", "room", "ref")
MAP_GTBERT = {"prov": "prov", "city": "city", "district": "district", "town": "town", "community": "community",
              "village_group": "community", "road": "road", "roadno": "roadno", "poi": "poi", "subpoi": "poi",
              "houseno": "houseno", "cellno": "room", "floorno": "room", "roomno": "room",
              "assist": "ref", "intersection": "ref", "distance": "ref"}
MAP_V0 = {"PROV": "prov", "CITY": "city", "DIST": "district", "TOWN": "town", "COMM": "community", "NVILL": "community",
          "ROAD": "road", "ROADNO": "roadno", "CMPD": "poi", "BLDG": "houseno", "ROOM": "room"}
MERGE = {"poi", "room"}


def to_annotation(spans, mapping):
    """Map to annotation types, keep non-overlapping (longest first), merge adjacent poi / room pieces."""
    # ties (same span, two types) go to the coarser type in TYPES order; set order is random per process
    cand = sorted({(mapping[t], a, b) for t, a, b in spans if t in mapping},
                  key=lambda s: (-(s[2] - s[1]), s[1], TYPES.index(s[0])))
    kept = []
    for t, a, b in cand:
        if all(b <= x or a >= y for _u, x, y in kept):
            kept.append((t, a, b))
    kept.sort(key=lambda s: s[1])
    out = []
    for t, a, b in kept:
        if out and out[-1][0] == t and t in MERGE and out[-1][2] == a:
            out[-1] = (t, out[-1][1], b)
        else:
            out.append((t, a, b))
    return {(t, a, b) for t, a, b in out}


def score(pairs, drop=()):
    """pairs: [(gold set, pred set)] of (type, a, b). Typed exact-match P/R/F1 per type and ALL;
    'ALL_untyped' = boundary-only. Types in `drop` are removed from both sides."""
    c = defaultdict(lambda: [0, 0, 0])
    for gold, pred in pairs:
        gold = {g for g in gold if g[0] not in drop}; pred = {p for p in pred if p[0] not in drop}
        for key, g, p in ((None, gold, pred),):
            for s in g:
                c[s[0]][2] += 1; c["ALL"][2] += 1
            for s in p:
                c[s[0]][1] += 1; c["ALL"][1] += 1
                if s in g:
                    c[s[0]][0] += 1; c["ALL"][0] += 1
        gb, pb = {(a, b) for _t, a, b in gold}, {(a, b) for _t, a, b in pred}
        c["ALL_untyped"][0] += len(gb & pb); c["ALL_untyped"][1] += len(pb); c["ALL_untyped"][2] += len(gb)
    res = {}
    for k, (tp, pr, gd) in c.items():
        p = tp / pr if pr else 0.0; r = tp / gd if gd else 0.0
        res[k] = {"tp": tp, "pred": pr, "gold": gd, "p": 100 * p, "r": 100 * r,
                  "f1": 100 * (2 * p * r / (p + r) if p + r else 0.0)}
    return res


if __name__ == "__main__":
    assert to_annotation({("poi", 5, 9), ("subpoi", 9, 11), ("cellno", 13, 16), ("floorno", 16, 18)}, MAP_GTBERT) == \
        {("poi", 5, 11), ("room", 13, 18)}
    assert to_annotation({("CMPD", 0, 4), ("BLDG", 4, 6)}, MAP_V0) == {("poi", 0, 4), ("houseno", 4, 6)}
    s = score([({("road", 0, 3), ("poi", 3, 7), ("ref", 7, 9)}, {("road", 0, 3), ("poi", 3, 6), ("town", 7, 9)})])
    assert s["ALL"]["tp"] == 1 and s["ALL"]["pred"] == 3 and s["ALL"]["gold"] == 3 and s["ALL_untyped"]["tp"] == 2
    s2 = score([({("road", 0, 3), ("ref", 7, 9)}, {("road", 0, 3)})], drop=("ref",))
    assert s2["ALL"]["f1"] == 100
    print("SELFTEST_PASSED")

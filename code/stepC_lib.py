# -*- coding: utf-8 -*-
"""Step C pure logic (no data access): teacher candidates -> latent "sites", and the site-marginal partial-label
loss on GlobalPointer scores. A site is a list of options (log prior, positives, explicit negatives); exactly one
option per site is assumed true. Every positive also makes all overlapping spans (any type) negative; spans that
no option speaks about stay unknown and do not enter the loss."""
import math
import sys
from pathlib import Path

import torch

from annot_common import TYPES, to_annotation

IDENT = {t: t for t in TYPES}
NONE_PRIOR = 0.5                         # a priori chance that a category head word is not a place name


def overlap(s, u):
    return s[1] < u[2] and u[1] < s[2]


def components(spans):
    comps = []
    for s in sorted(spans, key=lambda s: (s[1], s[2], s[0])):
        hit = [c for c in comps if any(overlap(s, u) for u in c)]
        comps = [c for c in comps if c not in hit] + [{s}.union(*hit)]
    return comps


def build_sites(it, arm):
    """it: one item of data/hotline_weak_train.json. arm 'ds': hard positives (dictionary names + building/room rule
    + ref lexicon, overlaps resolved longest-first). arm 'ours': record labelings (maximal ones; per connected
    component of overlapping spans the distinct restrictions are the options, prior ~ fields matched), then the rule /
    lexicon spans not touching a record span as hard positives, then category POI sites (candidates not touching
    either) with a 'none of them' option."""
    br = {tuple(x) for x in it["br"]}
    ref = {("ref", s, e) for s, e in it["ref"]}
    if arm == "ds":
        hard = to_annotation({tuple(x) for x in it["dict"]} | br | ref, IDENT)
        return [[(0.0, [s], [])] for s in sorted(hard, key=lambda s: s[1:])]
    labs = [(frozenset(tuple(s) for s in L), n_f) for L, _n_rec, n_f in it["rec"]]
    maxi = [(L, f) for L, f in labs if not any(L < M for M, _f in labs)]
    rec_spans = set().union(*(L for L, _f in maxi)) if maxi else set()
    sites = []
    for comp in components(rec_spans):
        opts = {}
        for L, f in maxi:
            r = frozenset(s for s in L if s in comp)
            if r:
                opts[r] = max(opts.get(r, 0), f)
        keep = sorted((r for r in opts if not any(r < q for q in opts)), key=sorted)
        z = sum(opts[r] for r in keep)
        sites.append([(math.log(opts[r] / z), sorted(r), []) for r in keep])
    hard = sorted((s for s in to_annotation(br | ref, IDENT) if not any(overlap(s, u) for u in rec_spans)), key=lambda s: s[1:])
    sites += [[(0.0, [s], [])] for s in hard]
    taken = rec_spans | set(hard)
    for cands in it["poi"]:
        cs = [("poi", s, e) for s, e in cands if not any(overlap(("poi", s, e), u) for u in taken)]
        if cs:
            sites.append([(math.log((1 - NONE_PRIOR) / len(cs)), [c], []) for c in cs] + [(math.log(NONE_PRIOR), [], cs)])
    return sites


def window_sites(sites, o, n, encode, c2i):
    """Sites lying entirely inside the window [o, o+n), shifted and encoded with encode(a, b) -> (i, j) or None
    into (type id, token start, token end). An option with an inexpressible positive is dropped."""
    out = []
    for options in sites:
        if not all(o <= s[1] and s[2] <= o + n for _lp, P, N in options for s in P + N):
            continue
        new = []
        for lp, P, N in options:
            ep = [encode(s[1] - o, s[2] - o) for s in P]
            if any(e is None for e in ep):
                continue
            Pe = [(c2i[s[0]], *e) for s, e in zip(P, ep)]
            Ne = [(c2i[s[0]], *e) for s in N for e in [encode(s[1] - o, s[2] - o)] if e is not None]
            if Pe or Ne:
                new.append((lp, Pe, Ne))
        if new:
            out.append(new)
    return out


def pool_sure(wsites):
    """Merge the single-option sites (certain positives, never overlapping one another) into one option, so the
    certain part of a window is scored like a fully labeled row (one pooled term per type, as in the public loss)
    and only the ambiguous sites add terms of their own."""
    sure = [s for s in wsites if len(s) == 1 and s[0][0] == 0.0 and not s[0][2]]
    rest = [s for s in wsites if not (len(s) == 1 and s[0][0] == 0.0 and not s[0][2])]
    return ([[(0.0, sorted(p for s in sure for p in s[0][1]), [])]] if sure else []) + rest


def hot_loss(S, L, wsites):
    """-sum_sites log sum_o pi_o exp(-l_o), l_o = GlobalPointer multilabel CE restricted to option o's positives and
    negatives, summed over types; divided by the number of types (the public loss is a per-type mean).
    S: [T, n, n] scores of one window (padding / lower triangle already at -1e12), L: its attention length."""
    T = S.shape[0]
    S = S[:, :L, :L]
    opts = [o for site in wsites for o in site]
    sid = [k for k, site in enumerate(wsites) for _o in site]
    O, d = len(opts), S.device
    r = torch.arange(L, device=d)
    neg = torch.zeros((O, L, L), device=d)
    P = [(q, t, i, j) for q, (_lp, Ps, _N) in enumerate(opts) for t, i, j in Ps]
    if P:
        q_, t_, i_, j_ = (torch.tensor(x, device=d) for x in zip(*P))
        conf = (r[None, :, None] <= j_[:, None, None]) & (r[None, None, :] >= i_[:, None, None])
        neg.index_add_(0, q_, conf.float())
    neg = ((neg > 0) & (r[:, None] <= r[None, :]))[:, None].expand(O, T, L, L).clone()
    pos = torch.zeros((O, T, L, L), dtype=torch.bool, device=d)
    if P:
        pos[q_, t_, i_, j_] = True
        neg[q_, t_, i_, j_] = False
    N = [(q, t, i, j) for q, (_lp, _P, Ns) in enumerate(opts) for t, i, j in Ns]
    if N:
        neg[tuple(torch.tensor(x, device=d) for x in zip(*N))] = True
    Sx = S.unsqueeze(0).expand(O, T, L, L)
    zero = S.new_zeros((O, T, 1))
    lse = lambda x, m: torch.logsumexp(torch.cat([torch.where(m, x, x.new_tensor(-1e12)).reshape(O, T, -1), zero], -1), -1)
    ell = (lse(Sx, neg) + lse(-Sx, pos)).sum(-1)
    v = torch.tensor([lp for lp, _P, _N in opts], device=d, dtype=S.dtype) - ell
    sid = torch.tensor(sid, device=d)
    return -sum(torch.logsumexp(v[sid == k], 0) for k in range(len(wsites))) / T


def selftest():
    torch.manual_seed(0)
    T, L = 3, 7
    S = torch.randn(T, L, L, dtype=torch.float64) * 3
    S = S - torch.tril(torch.ones(L, L, dtype=torch.float64), -1) * 1e12            # as the model masks it
    # 1) one option with every other span as explicit negative == the released multilabel CE summed over types
    allneg = [(t, i, j) for t in range(T) for i in range(L) for j in range(i, L) if (t, i, j) != (1, 2, 4)]
    got = hot_loss(S, L, [[(0.0, [(1, 2, 4)], allneg)]]) * T
    y = torch.zeros(T, L, L, dtype=torch.float64); y[1, 2, 4] = 1
    from runtime_resources import enable_upstream
    enable_upstream()
    from loss_function.loss_fun import multilabel_categorical_crossentropy
    ref = multilabel_categorical_crossentropy(y.reshape(T, -1), S.reshape(T, -1)).sum()
    assert torch.allclose(got, ref), (got, ref)
    # 2) conflict negatives: positive (2,4) forbids overlapping spans of any type, leaves the rest unknown
    loss = hot_loss(S.clone().requires_grad_(), L, [[(0.0, [(1, 2, 4)], [])]])
    S2 = S.clone().requires_grad_(); hot_loss(S2, L, [[(0.0, [(1, 2, 4)], [])]]).backward()
    gr = S2.grad
    for (i, j) in [(1, 2), (2, 3), (3, 5), (0, 6), (4, 4)]:
        assert all(gr[t, i, j] > 0 for t in range(T)), (i, j)            # pushed down
    for (i, j) in [(5, 6), (0, 1), (5, 5)]:
        assert all(gr[t, i, j] == 0 for t in range(T)), (i, j)           # unknown: untouched
    assert gr[1, 2, 4] < 0 and gr[0, 2, 4] > 0 and torch.isfinite(loss)
    # 3) marginal over two options == -log(pi1 e^-l1 + pi2 e^-l2)
    o1, o2 = (math.log(0.3), [(0, 1, 2)], []), (math.log(0.7), [(2, 1, 3)], [])
    l1, l2 = hot_loss(S, L, [[(0.0, *o1[1:])]]) * T, hot_loss(S, L, [[(0.0, *o2[1:])]]) * T
    both = hot_loss(S, L, [[o1, o2]]) * T
    assert torch.allclose(both, -torch.log(0.3 * torch.exp(-l1) + 0.7 * torch.exp(-l2)))
    # 4) a 'none' option only pushes its candidates down (for their type)
    S3 = S.clone().requires_grad_(); hot_loss(S3, L, [[(0.0, [], [(0, 1, 2), (0, 2, 2)])]]).backward()
    assert S3.grad[0, 1, 2] > 0 and S3.grad[0, 2, 2] > 0 and S3.grad[1, 1, 2] == 0 and S3.grad.abs().sum() > 0
    # 5) sites
    it = {"rec": [[[["road", 0, 3], ["roadno", 3, 6]], 5, 3], [[["road", 0, 3], ["poi", 3, 7]], 2, 2],
                  [[["road", 0, 3]], 9, 2]],
          "dict": [["road", 0, 3], ["poi", 3, 7], ["community", 4, 6]], "br": [["room", 9, 12]], "ref": [[7, 9], [4, 5]],
          "poi": [[[10, 14], [12, 14]], [[15, 18], [16, 18]]]}
    s = build_sites(it, "ours")
    assert [(0.0, [("road", 0, 3)], [])] in s                                       # agreed by every record
    alt = [x for x in s if len(x) == 2 and x[0][1] and x[0][1][0][0] in ("poi", "roadno")][0]
    assert {o[1][0] for o in alt} == {("roadno", 3, 6), ("poi", 3, 7)}
    assert {o[1][0]: round(math.exp(o[0]), 6) for o in alt} == {("roadno", 3, 6): 0.6, ("poi", 3, 7): 0.4}
    assert [(0.0, [("ref", 7, 9)], [])] in s and not any(("ref", 4, 5) in o[1] for x in s for o in x)
    assert not any(o[1] and o[1][0][1] == 10 for x in s for o in x)                # candidate overlapping the room span
    poi = [x for x in s if x[-1][1] == [] and len(x) == 3][0]
    assert poi[-1] == (math.log(0.5), [], [("poi", 15, 18), ("poi", 16, 18)])
    d = build_sites(it, "ds")
    assert {x[0][1][0] for x in d} == {("road", 0, 3), ("poi", 3, 7), ("room", 9, 12), ("ref", 7, 9)}
    ws = window_sites(s, 0, 10, lambda a, b: (a + 1, b) if b <= 9 else None, {t: k for k, t in enumerate(TYPES)})
    assert all(o[1] == [] or o[1][0][2] <= 9 for x in ws for o in x) and len(ws) >= 2
    ps = pool_sure(ws)
    assert len(ps) == len(ws) - sum(len(x) == 1 for x in ws) + 1 and len(ps[0]) == 1
    assert sorted(ps[0][0][1]) == sorted(p for x in ws if len(x) == 1 for p in x[0][1])
    one = hot_loss(S, L, [[(0.0, [(0, 0, 1), (2, 3, 4)], [])]]) * T                  # pooled == one labeled row
    y = torch.zeros(T, L, L, dtype=torch.float64); y[0, 0, 1] = 1; y[2, 3, 4] = 1
    conf = torch.zeros(L, L, dtype=torch.bool)
    for i, j in ((0, 1), (3, 4)):
        conf |= (torch.arange(L)[:, None] <= j) & (torch.arange(L)[None, :] >= i)
    masked = torch.where(conf | (y > 0), S, torch.tensor(-1e12, dtype=S.dtype))       # unknown spans left out
    assert torch.allclose(one, multilabel_categorical_crossentropy(y.reshape(T, -1), masked.reshape(T, -1)).sum())
    print("SELFTEST_PASSED")


if __name__ == "__main__":
    selftest()

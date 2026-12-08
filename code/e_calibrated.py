"""Groupwise Platt calibration and F1/2 iteration from the final calibration implementation."""
import argparse, json
from pathlib import Path
import numpy as np
from annot_common import TYPES, to_annotation
NAMEK = ('poi','community','road','roadno')
GROUP = {'poi':'poi','road':'road','community':'name_other','roadno':'name_other'}
group = lambda t: GROUP.get(t, 'other')
IDENT = {t:t for t in TYPES}
sigmoid = lambda z: 0.5 * (1 + np.tanh(np.asarray(z)/2))
f1 = lambda S: 200 * S[...,0] / np.maximum(S[...,1]+S[...,2],1)
def penalized_nll(w, x, y, lam=1e-3):
    z = w[0] * x + w[1]
    return float((y * np.logaddexp(0, -z) + (1 - y) * np.logaddexp(0, z)).sum() + lam / 2 * (w @ w))

def platt(x, y, lam=1e-3):
    """Penalized logistic fit with Newton steps and backtracking."""
    w = np.array([1.0, 0.0])
    X = np.stack([x, np.ones_like(x)], 1)
    for _ in range(500):
        p = sigmoid(X @ w)
        g = X.T @ (p - y) + lam * w
        H = (X * (p * (1 - p))[:, None]).T @ X + lam * np.eye(2)
        step, t, f0 = np.linalg.solve(H, g), 1.0, penalized_nll(w, x, y, lam)
        while penalized_nll(w - t * step, x, y, lam) > f0 - 1e-4 * t * float(g @ step) and t > 1e-12:
            t /= 2
        w = w - t * step
        if np.abs(t * step).max() < 1e-10:
            break
    assert penalized_nll(w, x, y, lam) <= penalized_nll(np.zeros(2), x, y, lam), "PLATT_NOT_CONVERGED"  # convex: optimum beats (0, 0)
    return w

def fit(scores, cal_items):
    """Per type group (a, b) on the calibration texts (default: the earlier 100): candidate spans with score > -3,
    label = exact gold match."""
    xs, ys = {}, {}
    for it in cal_items:
        for t, a, b, s in scores[it["key"]]:
            xs.setdefault(group(t), []).append(s); ys.setdefault(group(t), []).append(float((t, a, b) in it["gold"]))
    return {g: platt(np.array(xs[g]), np.array(ys[g])) for g in xs}, {g: len(xs[g]) for g in xs}

def decode(scores, key, cal, tau):
    keep = set()
    for t, a, b, s in scores[key]:
        w = cal.get(group(t))
        if w is not None and sigmoid(w[0] * s + w[1]) > tau:
            keep.add((t, a, b))
    return to_annotation(keep, IDENT)

def counts(its, pred_of, metric):
    keep = (lambda x: True) if metric == "all" else (lambda x: x[0] in NAMEK)
    return np.array([[len({x for x in it["gold"] if keep(x)} & {x for x in pred_of(it) if keep(x)}),
                      len({x for x in pred_of(it) if keep(x)}), len({x for x in it["gold"] if keep(x)})] for it in its], float)

def fixed_point(scores, cal, cal_items):
    tau, trace = 0.5, []
    for _ in range(10):
        f = f1(counts(cal_items, lambda it: decode(scores, it["key"], cal, tau), "all").sum(0)) / 100
        trace.append({"tau": round(tau, 4), "calibration_f1": round(100 * f, 2),
                      "converged": bool(abs(f / 2 - tau) < 1e-4)})
        if abs(f / 2 - tau) < 1e-4:
            break
        tau = f / 2
    return tau, trace

def load_items(path):
    rows = json.loads(Path(path).read_text(encoding='utf-8'))
    return [{**r, 'gold':{tuple(s) for s in r['gold']}} for r in rows]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scores', required=True)
    ap.add_argument('--calibration', required=True)
    ap.add_argument('--evaluate', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    scores = json.loads(Path(a.scores).read_text(encoding='utf-8'))
    items = load_items(a.calibration)
    evaluation = load_items(a.evaluate)
    if {x['key'] for x in items} & {x['key'] for x in evaluation}:
        raise ValueError('Calibration and evaluation keys must be disjoint')
    params, n = fit(scores, items)
    tau, trace = fixed_point(scores, params, items)
    result = {'tau':float(tau), 'iteration_limit':10,
              'converged':trace[-1]['converged'],
              'trace':trace, 'parameters':{g:w.tolist() for g,w in params.items()}, 'candidates_per_group':n,
              'all_f1':float(f1(counts(evaluation, lambda it:decode(scores,it['key'],params,tau),'all').sum(0))),
              'predictions':{it['key']:sorted(decode(scores,it['key'],params,tau)) for it in evaluation}}
    Path(a.output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('tau','all_f1','converged')}))
if __name__ == '__main__':
    main()

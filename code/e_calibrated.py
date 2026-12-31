"""Groupwise Platt calibration and F1/2 iteration for typed address spans."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from annot_common import TYPES, to_annotation
from evaluate import checked_spans, valid_id
from pool_keys import read_json
from span_counts import FOUR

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
    """Per type group (a, b) on the calibration texts (default: the earlier 100): candidates filtered above -3 before score rounding,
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
    keep = (lambda x: True) if metric == "all" else (lambda x: x[0] in FOUR)
    rows = []
    for item in its:
        g = {x for x in item["gold"] if keep(x)}
        p = {x for x in pred_of(item) if keep(x)}
        rows.append((len(g & p), len(p), len(g)))
    return np.array(rows, float)


def fixed_point(scores, cal, cal_items):
    tau, trace = 0.5, []
    for _ in range(10):
        f = f1(counts(cal_items, lambda it: decode(scores, it["key"], cal, tau), "all").sum(0)) / 100
        trace.append({"tau": round(tau, 4), "calibration_f1": round(100 * f, 2),
                      "converged": bool(abs(f / 2 - tau) < 1e-4)})
        if abs(f / 2 - tau) < 1e-4:
            break
        tau = f / 2
    # Round only once for decoding, as in the consensus evaluation.
    return round(float(tau), 4), trace


def load_items(path):
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty array of labeled records")
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a labeled record with key and gold")
        key = valid_id(row.get("key"))
        if key in seen:
            raise ValueError("Duplicate key in labeled records")
        seen.add(key)
        row["gold"] = checked_spans(row.get("gold"), row.get("text"))
    return rows


def validate_scores(scores, calibration, evaluation):
    if not isinstance(scores, dict):
        raise ValueError("Expected an object of candidate lists keyed by ID")
    texts = {row["key"]: row.get("text") for row in calibration + evaluation}
    if len(texts) != len(calibration) + len(evaluation):
        raise ValueError("Calibration and evaluation keys must be disjoint")
    if not texts.keys() <= scores.keys():
        raise ValueError("Missing scores for calibration or evaluation records")
    for key, rows in scores.items():
        valid_id(key)
        if not isinstance(rows, list):
            raise ValueError("Expected a list of scored candidates")
        spans = []
        for row in rows:
            if not isinstance(row, list) or len(row) != 4:
                raise ValueError("Expected [type, start, end, raw_score]")
            if type(row[3]) not in (float, int) or not math.isfinite(row[3]):
                raise ValueError("Expected a finite numeric score")
            # The archive already applied the cutoff before rounding.
            spans.append(row[:3])
        checked_spans(spans, texts.get(key))


def calibrate(scores, items, evaluation):
    validate_scores(scores, items, evaluation)
    params, n = fit(scores, items)
    tau, trace = fixed_point(scores, params, items)
    predictions = {it["key"]: sorted(decode(scores, it["key"], params, tau)) for it in evaluation}
    totals = counts(evaluation, lambda it: predictions[it["key"]], "all").sum(0)
    return {"tau": float(tau), "iteration_limit": 10, "converged": trace[-1]["converged"],
            "trace": trace, "parameters": {g: w.tolist() for g, w in params.items()},
            "candidates_per_group": n, "all_f1": float(f1(totals)), "predictions": predictions}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--evaluate", required=True)
    ap.add_argument("--output", type=Path, required=True, help="New JSON file (never overwritten)")
    args = ap.parse_args()
    result = calibrate(read_json(args.scores), load_items(args.calibration), load_items(args.evaluate))
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(output)
    print(json.dumps({k: result[k] for k in ("tau", "all_f1", "converged")}))


if __name__ == "__main__":
    main()

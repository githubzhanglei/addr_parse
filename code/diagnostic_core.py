"""Pointer score decoding extracted from the final diagnostic helper."""
import math
from collections import defaultdict
import numpy as np
def require(ok: bool, code: str) -> None:
    if not ok:
        raise ValueError(code)

def legacy_decode(start: int, end: int, offsets: list[tuple[int, int]]):
    if start < 0 or end < start or end >= len(offsets):
        return None
    begin, finish = offsets[start][0], offsets[end][1]
    return (begin, finish) if finish > begin else None

def scan_scores(scores: np.ndarray, offsets: list[tuple[int, int]],
                attention: np.ndarray, categories: list[str]):
    """Actual >0 output uses legacy decoding; candidates use legal visible tokens."""
    require(scores.ndim == 3 and scores.shape[0] == len(categories)
            and scores.shape[1:] == (len(offsets), len(offsets)), "SCORE_SHAPE_INVALID")
    predicted = set()
    predicted_scores = {}
    for cat, start, end in np.argwhere(scores > 0):
        boundary = legacy_decode(int(start), int(end), offsets)
        if boundary is None:
            continue
        key = (categories[int(cat)], *boundary)
        predicted.add(key)
        value = float(scores[int(cat), int(start), int(end)])
        predicted_scores[key] = max(value, predicted_scores.get(key, -math.inf))

    best_token_scores = np.max(scores, axis=0)
    boundary_best = {}
    boundary_pairs = defaultdict(list)
    valid = [i for i, (begin, end) in enumerate(offsets)
             if bool(attention[i]) and begin < end]
    for position, start in enumerate(valid):
        for end in valid[position:]:
            boundary = legacy_decode(start, end, offsets)
            if boundary is None:
                continue
            value = float(best_token_scores[start, end])
            require(math.isfinite(value), "LEGAL_SCORE_NONFINITE")
            boundary_pairs[boundary].append((start, end))
            if value > boundary_best.get(boundary, -math.inf):
                boundary_best[boundary] = value
    ordered = sorted(boundary_best, key=lambda b: (-boundary_best[b], b[0], b[1]))
    candidate_sets = {"POSITIVE_BOUNDARY": {(a, b) for _t, a, b in predicted}}
    for k in (32, 64, 128):
        candidate_sets[f"TOP{k}"] = set(ordered[:k])
    require(candidate_sets["TOP32"] <= candidate_sets["TOP64"] <= candidate_sets["TOP128"],
            "CANDIDATE_NESTING_INVALID")
    return predicted, predicted_scores, candidate_sets, boundary_pairs

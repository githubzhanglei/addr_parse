"""Offline checks on invented spans, count tables, matched lookup and paired intervals."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
EX = ROOT / "examples"
sys.path.insert(0, str(CODE))
from paired_sensitivity import analyze, read_rows


def call(name, *args):
    return subprocess.check_output([sys.executable, str(CODE / name), *map(str, args)], text=True)


def put(p, obj):
    p.write_text(json.dumps(obj), encoding="utf-8")


def fixture():
    gold, preds = [], {}
    for i in range(4):
        spans = [["road", 0, 3]]
        if i == 0:
            spans += [["roadno", 3, 5], ["houseno", 5, 7]]
        if i == 2:
            spans += [["poi", 3, 6]]
        gold.append(dict(item=str(i), stratum=str(i // 2), cluster=str([0, 1, 0, 2][i]),
                         near=int(i == 0), gold=spans))
        for seed in (1234, 2025, 42):
            for m in ("C", "C_lookup", "D"):
                miss = ((m == "C" and i == 0) or
                        (m in ("C", "C_lookup") and i == 2 and seed != 42) or
                        (m == "D" and i == 3 and seed == 42))
                pred = [x for x in spans if x[0] != "houseno" and not (miss and x[0] == "road")]
                preds.setdefault((m, str(seed)), {})[str(i)] = pred
    return gold, preds


def check_counts(tmp):
    gold, preds = fixture()
    put(tmp / "gold.json", gold)
    args = []
    for (m, seed), pred in preds.items():
        p = tmp / (m + seed + ".json")
        put(p, {"pred": pred})
        args += ["--pred", m, seed, p]
    csvpath = tmp / "counts.csv"
    call("span_counts.py", tmp / "gold.json", csvpath, *args)
    assert csvpath.read_text() == (EX / "paired_counts.csv").read_text()
    with csvpath.open() as f:
        rows = list(csv.DictReader(f))
    for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], tp=999)] + rows[1:]):
        try:
            read_rows(bad)
        except ValueError:
            continue
        raise AssertionError("Invalid table accepted")
    result = json.loads(call("paired_sensitivity.py", csvpath))
    assert (result["n_items"], result["n_near"], result["n_clusters"], result["largest_cluster"]) == (4, 1, 3, 2)
    a = result["analyses"]
    v = a["all"]["four_type"]["C"]
    # Six gold spans. The missing building is outside the four types.
    assert np.isclose(v["target_f1"], (100 + 100 + 1000/11) / 3)
    assert np.isclose(v["baseline_f1"], (80 + 80 + 1000/11) / 3)
    assert np.isclose(v["difference"], 40/3)
    assert a["omit_near"]["road"]["C_lookup"] == a["omit_near"]["road"]["C"]
    assert a["cluster"]["four_type"]["C"]["difference"] == v["difference"]
    for metrics in a.values():
        assert set(metrics) == {"four_type", "road", "poi"}
        assert metrics["poi"]["C"] == dict(target_f1=100, baseline_f1=100,
                                           difference=0, ci95=[0, 0])
    expected = json.loads((EX / "paired_expected.json").read_text())
    for method, metrics in expected["analyses"].items():
        for metric, controls in metrics.items():
            for control, fields in controls.items():
                for k, value in fields.items():
                    np.testing.assert_allclose(a[method][metric][control][k], value, atol=1e-9)
    check_poi(rows)


def check_poi(rows):
    # C misses the only POI on seed 42. D adds one, one and two false
    # positives on item 0, which shares a cluster with the true POI on item 2.
    for r in rows:
        if r["type"] != "poi":
            continue
        if (r["system"], r["item"], r["seed"]) == ("C", "2", "42"):
            r.update(tp=0, pred=0)
        if (r["system"], r["item"]) == ("D", "0"):
            r.update(pred=2 if r["seed"] == "42" else 1)
    data = read_rows(rows)
    a = analyze(*data)["analyses"]
    target = (200/3 + 200/3 + 50) / 3
    baseline = 200/3
    delta = target - baseline
    # The lowest stratified difference draws item 0 twice and item 2 once.
    low = (50 + 50 + 100/3) / 3 - baseline
    # Omitting near duplicates removes item 0. A cluster draw either keeps
    # the two items together or scores both systems at zero for absent POIs.
    for method, score, interval in [("all", target, [low, 100/3]),
                                    ("omit_near", 100, [0, 100/3]),
                                    ("cluster", target, [delta, 0])]:
        v = a[method]["poi"]["C"]
        np.testing.assert_allclose([v["target_f1"], v["baseline_f1"], v["difference"]],
                                   [score, baseline, score - baseline], atol=1e-9)
        np.testing.assert_allclose(v["ci95"], interval, atol=1e-9)
    rev = analyze(*data, target="C")["analyses"]["all"]["poi"]["D"]
    np.testing.assert_allclose(rev["difference"], -delta)
    np.testing.assert_allclose(rev["ci95"], [-100/3, -low])


def check_lookup(tmp):
    put(tmp / "roads", {"roads": ["ab", "abc", "abcd", "cde", "ef"]})
    payload = {"train": {"a": "abcdef"}, "eval400": [{"key": "a", "text": "abcdef"}]}
    put(tmp / "payload", payload)
    put(tmp / "span", {"id": "a", "spans": []})
    put(tmp / "pred", {"pred": {"a": [["poi", 0, 2]]}})
    opts = ["--roads", tmp / "roads", "--payload", tmp / "payload", "--out", tmp, "--predictions"]
    call("matched_lookup.py", "labels", *opts, tmp / "span")
    call("matched_lookup.py", "lookup", *opts, tmp / "pred")
    assert json.loads((tmp / "P.json").read_text())["labels"] == {"86f7e437fa": []}
    assert json.loads((tmp / "PK.json").read_text())["labels"] == {"86f7e437fa": [["road", 0, 4]]}
    assert json.loads((tmp / "lookup.json").read_text())["pred"]["a"] == [["poi", 0, 2], ["road", 2, 5]]


def check_coverage(tmp):
    rows = [
        dict(item="a", stratum="x", text="abc123", gold=[["road",0,3]]),
        dict(item="b", stratum="x", text="abcxyz", gold=[["poi",0,3],["road",3,6]]),
        dict(item="c", stratum="y", text="xyz", gold=[["road",0,3]]),
        dict(item="d", stratum="y", text="ab", gold=[]),
    ]
    put(tmp/"annotated", rows)
    put(tmp/"train", {"train":{"x":"abc123", "y":"xy"}})
    call("local_groups.py",tmp/"train",tmp/"annotated",tmp/"grouped")
    groups = json.loads((tmp/"grouped").read_text())
    assert [r["cluster"] for r in groups] == ["a","a","a","d"]
    assert [r["near"] for r in groups] == [1,0,0,0]
    put(tmp/"scores", {"a":[["road",0,3,0]], "b":[["road",3,6,1]], "c":[], "d":[]})
    call("decode_archive.py",tmp/"scores",tmp/"decoded")
    put(tmp/"perfect", {"pred":{r["item"]:r["gold"] for r in rows}})
    call("road_counts.py",tmp/"annotated",tmp/"roads",tmp/"recall",
         "--pred","D","1",tmp/"perfect","--pred","C","1",tmp/"decoded")
    for group, delta in [("listed",100),("unlisted",50)]:
        x=json.loads(call("unlisted_recall.py",tmp/"recall"/(group+".csv")))
        assert x["differences_pp"]["C"]["difference"] == delta
    v=json.loads(call("unlisted_recall.py",EX/"sample_recall.csv"))["differences_pp"]["C_lookup"]
    assert np.isclose(v["difference"],50/3) and np.allclose(v["ci95"],[-50,50])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        check_counts(Path(d))
        check_lookup(Path(d))
        check_coverage(Path(d))
    print("Matched lookup, typed counts, paired intervals and input checks passed.")

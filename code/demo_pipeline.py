"""Run the label-selection and evaluation CLIs on two fictional fixtures, offline."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from matched_lookup import complete, read, write
from pool_keys import short

CODE = Path(__file__).resolve().parent
EX = CODE.parent / "examples"


def lines(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def call(folder, script, *args):
    cmd = [sys.executable, "-B", str(CODE / (script + ".py")), *map(str, args)]
    out = subprocess.run(cmd, cwd=folder, stdout=subprocess.PIPE, check=True, encoding="utf-8")
    return json.loads(out.stdout) if out.stdout.strip() else None


def check_equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"Unexpected {label} in the fictional example")


def label_example(folder):
    data = read(EX / "agreement_demo.json")
    cases = data["cases"]
    texts = {c["id"]: c["text"] for c in cases}
    # A separate mapping is used for the opaque keys in the label files.
    keys = {k: short(k) for k in texts}
    write(folder / "local_payload.json", {"train": texts})
    write(folder / "weak_pool.json", {"items": [{"id": k} for k in texts]})
    write(folder / "local_roads.json", {"roads": data["roads"]})
    lines(folder / "source.jsonl", (dict(id=c["id"], spans=c["source"]) for c in cases))
    write(folder / "scores.json", {keys[c["id"]]: c["scores"] for c in cases})
    call(folder, "matched_lookup", "labels", "--payload", "local_payload.json",
         "--roads", "local_roads.json", "--predictions", "source.jsonl", "--out", "local_labels")
    stats = call(folder, "joint_labels", "--source", "local_labels/P.json",
                 "--directory", "local_labels/PK.json", "--pool-scores", "scores.json", "--out", "joint")
    budget = stats["agreement"]["added"]
    high = call(folder, "high_score", "--source", "local_labels/P.json", "--scores", "scores.json",
                "--count", budget, "--output", "joint/high_score.json")
    audit = call(folder, "selection_audit", "train", "local_payload.json", "local_labels/P.json",
                 "joint/model.json", "local_roads.json", "joint/high_score.json")
    check_equal((budget, high["added"], audit["high_only"]["n"]), (3, 3, 2), "selection counts")
    check_equal(audit["surface_stats"], dict(agreement_distinct=3, high_distinct=3,
                agreement_only_in_shared=0, high_only_in_shared=0), "road name counts")
    # The illustrative labels themselves are scored. No model is fitted here.
    refs = [dict(item=c["id"], text=c["text"], stratum="example", gold=c["gold"]) for c in cases]
    write(folder / "annotated.json", refs)
    expected = read(EX / "agreement_expected.json")
    files = {"list": "local_labels/PK", "parser": "joint/model",
             "agreement": "joint/agreement", "high": "joint/high_score"}
    errors = {}
    args = []
    for method, path in files.items():
        labels = read(folder / (path + ".json"))["labels"]
        pred = {k: labels[keys[k]] for k in keys}
        for c in cases:
            k = c["id"]
            additions = [["road", a, b] for a, b in expected["choices"][k][method]]
            check_equal(sorted(pred[k]), sorted(c["source"] + additions), method)
        if method in ("agreement", "high"):
            name = method + ".json"
            write(folder / name, {"pred": pred})
            errors[method] = call(folder, "road_errors", "annotated.json", name)["per_file"][0]
            args.extend(["--pred", method, "1234", name])
    check_equal(errors, expected["errors"], "error counts")
    call(folder, "road_counts", "annotated.json", "local_roads.json", "recall", *args)
    recall = {}
    for subset in ("listed", "unlisted"):
        result = call(folder, "unlisted_recall", f"recall/{subset}.csv", "--target", "agreement")
        recall[subset] = result["recall_percent"]
    check_equal(recall["unlisted"], {"agreement": 0, "high": 100}, "unlisted recall")
    return dict(reports=len(cases), additions_per_rule=budget, shared=budget-audit["high_only"]["n"],
                surface_stats=audit["surface_stats"], errors=errors, recall_percent=recall)


def calibration_example(folder):
    # The empty source output plus fictional list matches stands in for a teacher.
    roads = set(read(EX / "fictional_roads.json")["roads"])
    with (EX / "fictional_work_orders.jsonl").open(encoding="utf-8") as src:
        texts = {r["id"]: r["text"] for r in map(json.loads, src)}
    evaluation = read(EX / "evaluation.json")
    refs = [dict(item=r["key"], text=texts[r["key"]], gold=r["gold"]) for r in evaluation]
    write(folder / "evaluation_reference.json", refs)
    lines(folder / "teacher.jsonl", (dict(id=r["item"], spans=complete(r["text"], [], roads))
                                     for r in refs))
    call(folder, "e_calibrated", "--scores", EX / "fictional_scores.json", "--calibration",
         EX / "calibration.json", "--evaluate", EX / "evaluation.json", "--output", "calibrated.json")
    result = call(folder, "score_runs", "evaluation_reference.json", "--pred", 1234,
                  "calibrated.json", "--teacher", "teacher.jsonl", "--draws", 2000)
    check_equal(result["four"]["mean_f1"], 100.0, "calibration fixture")
    return result["four"]["per_seed"]["1234"]


def run(folder):
    summary = {"scope": "Fictional labels and scores only", "selection": label_example(folder),
               "calibration_example": calibration_example(folder)}
    write(folder / "summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False))
    print("FICTIONAL_PIPELINE_OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Retain the synthetic files in a new directory")
    args = parser.parse_args()
    if args.out is None:
        with TemporaryDirectory() as temp:
            run(Path(temp))
    else:
        folder = args.out.resolve()
        if folder.is_relative_to(CODE.parent):
            parser.error("Choose a new output directory outside the software tree")
        folder.mkdir(parents=True, exist_ok=False)
        run(folder)

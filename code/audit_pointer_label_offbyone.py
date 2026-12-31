"""Appendix A pointer-label endpoint audit; explicit local inputs, aggregate outputs.

The audit logic is retained from the authors' original endpoint audit. It measures
labelability for the specified public-data preparation, not the upstream authors'
unknown training runs. Input text is never printed or written to audit outputs.
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

DATASETS = ("CADD", "GeoETA")
SPLITS = ("train", "dev", "test")
SOURCE_REPO_LINES = (
    "data_processing/data_process_for_le.py stores (start, end+1, label) and "
    "resolves end_mapping[end]; utils/tools.py maps each token's last character"
)

def write_csv(name, rows):
    if not rows:
        return
    path = OUT / name
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def token_maps(text, tokenizer):
    tokens = tokenizer.tokenize(text, max_length=MAX_LEN, add_special_tokens=True)
    mapping = token_rematch().rematch(text, tokens)
    starts = {chars[0]: index for index, chars in enumerate(mapping) if chars}
    ends = {chars[-1]: index for index, chars in enumerate(mapping) if chars}
    return starts, ends

def audit(tokenizer):
    summary_rows = []
    type_rows = []

    for dataset in DATASETS:
        for split in SPLITS:
            path = DATA_ROOT / dataset / (split + ".json")
            if not path.exists():
                continue
            rows = json.loads(path.read_text(encoding="utf-8"))
            total = 0
            repo_ok = 0
            fixed_ok = 0
            reasons = Counter()
            per_type_total = Counter()
            per_type_lost = Counter()

            for row in rows:
                text = row["text"]
                starts, ends = token_maps(text, tokenizer)
                for entity in row.get("labels", []):
                    start = int(entity.get("start_idx", -1))
                    end = int(entity.get("end_idx", -1))
                    label_type = str(entity.get("type"))
                    if not 0 <= start <= end < len(text):
                        continue
                    total += 1
                    per_type_total[label_type] += 1
                    native_end = end + 1
                    ok_repo = (
                        start in starts and native_end in ends
                        and starts[start] < MAX_LEN and ends[native_end] < MAX_LEN
                    )
                    ok_fixed = (
                        start in starts and end in ends
                        and starts[start] < MAX_LEN and ends[end] < MAX_LEN
                    )
                    repo_ok += int(ok_repo)
                    fixed_ok += int(ok_fixed)
                    if not ok_repo:
                        per_type_lost[label_type] += 1
                        if start not in starts:
                            reasons["start_not_token_initial"] += 1
                        elif native_end >= len(text):
                            reasons["end_plus_one_past_end_of_text"] += 1
                        elif native_end not in ends:
                            reasons["end_plus_one_falls_inside_a_token"] += 1
                        else:
                            reasons["beyond_max_len"] += 1

            summary_rows.append({
                "dataset": dataset,
                "split": split,
                "n_addresses": len(rows),
                "gold_spans_all_types": total,
                "labelable_repo_convention": repo_ok,
                "labelable_inclusive_end_convention": fixed_ok,
                "dropped_by_repo_convention": total - repo_ok,
                "dropped_share": (total - repo_ok) / total if total else 0.0,
                "labelable_share_repo": repo_ok / total if total else 0.0,
                "labelable_share_fixed": fixed_ok / total if total else 0.0,
                "reason_start_not_token_initial": reasons["start_not_token_initial"],
                "reason_end_plus_one_past_end_of_text": reasons["end_plus_one_past_end_of_text"],
                "reason_end_plus_one_falls_inside_a_token": reasons["end_plus_one_falls_inside_a_token"],
                "reason_beyond_max_len": reasons["beyond_max_len"],
                "max_len": MAX_LEN,
                "source_data": f"{dataset}/{split}.json",
                "source_repo_lines": SOURCE_REPO_LINES,
            })
            for label_type, n in sorted(per_type_total.items(), key=lambda kv: -kv[1]):
                type_rows.append({
                    "dataset": dataset,
                    "split": split,
                    "type": label_type,
                    "gold_spans": n,
                    "dropped_by_repo_convention": per_type_lost[label_type],
                    "dropped_share": per_type_lost[label_type] / n if n else 0.0,
                    "source_data": f"{dataset}/{split}.json",
                })
    return summary_rows, type_rows

def main():
    global OUT, DATA_ROOT, MAX_LEN, token_rematch
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',type=Path,required=True,help='Prepared public CADD/GeoETA directories')
    ap.add_argument('--tokenizer',type=Path,required=True,help='Local bert-base-chinese tokenizer directory')
    ap.add_argument('--upstream',type=Path,required=True,help='Separately obtained GTBERT-Pointer source root')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--max-len',type=int,default=128)
    ap.add_argument('--do-lower-case', action='store_true',
                    help='Match the model tokenizer. Omit to retain the historical endpoint audit.')
    args=ap.parse_args()
    if args.max_len<2: ap.error('--max-len must be at least 2')
    OUT, DATA_ROOT, MAX_LEN=args.output,args.data_root,args.max_len
    present=[DATA_ROOT/d/(s+'.json') for d in DATASETS for s in SPLITS if (DATA_ROOT/d/(s+'.json')).is_file()]
    if not present: ap.error('No public split JSON files were found')
    sys.path.insert(0,str(args.upstream.resolve()))
    from transformers import BertTokenizerFast
    from utils.tools import token_rematch
    tokenizer=BertTokenizerFast.from_pretrained(str(args.tokenizer),do_lower_case=args.do_lower_case,local_files_only=True)
    summary,by_type=audit(tokenizer)
    if OUT.exists() and any(OUT.iterdir()): ap.error('Choose a new or empty output directory')
    OUT.mkdir(parents=True,exist_ok=True)
    write_csv('offbyone_span_loss_summary.csv',summary)
    write_csv('offbyone_span_loss_by_type.csv',by_type)
    (OUT/'manifest.json').write_text(json.dumps({
        'max_len':MAX_LEN,'do_lower_case':args.do_lower_case,'scope':'Labelability on the supplied public-data preparation',
        'privacy':'Aggregate counts only; no text or per-address record persisted',
        'source_convention':SOURCE_REPO_LINES
    },indent=2)+'\n',encoding='utf-8')
    for row in summary:
        print(json.dumps({k:row[k] for k in ('dataset','split','gold_spans_all_types','labelable_repo_convention','labelable_inclusive_end_convention','dropped_share')},ensure_ascii=False))

if __name__=='__main__':
    main()

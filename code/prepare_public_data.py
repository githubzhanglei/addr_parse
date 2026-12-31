"""Convert separately acquired public archives and build text-derived administrative features."""
from __future__ import annotations
import argparse,json,zipfile
from pathlib import Path
from prepare_gtbert_text_admin5_20260614 import load_admin_names,build_prefix_admin_ids
def build_admin_ids(text_len,labels):
    return [0]*text_len
def parse_bio_tokens(token_label_pairs: list[tuple[str, str]]) -> dict:
    text_parts: list[str] = []
    char_tags: list[tuple[int, int, str]] = []
    pos = 0
    for token, tag in token_label_pairs:
        start = pos
        text_parts.append(token)
        pos += len(token)
        end = pos - 1
        char_tags.append((start, end, tag))

    labels: list[dict] = []
    current_type: str | None = None
    current_start: int | None = None
    current_end: int | None = None

    def flush() -> None:
        nonlocal current_type, current_start, current_end
        if current_type is not None and current_start is not None and current_end is not None:
            labels.append({"start_idx": current_start, "end_idx": current_end, "type": current_type})
        current_type = None
        current_start = None
        current_end = None

    for start, end, tag in char_tags:
        if tag == "O" or not tag:
            flush()
            continue
        if "-" in tag:
            prefix, ent_type = tag.split("-", 1)
        else:
            prefix, ent_type = "B", tag
        if prefix in {"B", "S"}:
            flush()
            current_type = ent_type
            current_start = start
            current_end = end
            if prefix == "S":
                flush()
        elif prefix in {"I", "M", "E"}:
            if current_type != ent_type or current_start is None:
                flush()
                current_type = ent_type
                current_start = start
            current_end = end
            if prefix == "E":
                flush()
        else:
            flush()
    flush()

    text = "".join(text_parts)
    return {"text": text, "labels": labels, "admin": build_admin_ids(len(text), labels)}

def convert_cadd(source_zip: Path, out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with zipfile.ZipFile(source_zip) as zf:
        labels = [line.strip() for line in zf.read("labels.txt").decode("utf-8").splitlines() if line.strip()]
        (out_dir / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
        for split in ["train", "dev", "test"]:
            raw = zf.read(f"{split}.txt").decode("utf-8").strip()
            records = []
            for group in raw.split("\n\n"):
                pairs: list[tuple[str, str]] = []
                for line in group.splitlines():
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue
                    token = "".join(parts[:-1])
                    tag = parts[-1]
                    pairs.append((token, tag))
                if pairs:
                    records.append(parse_bio_tokens(pairs))
            (out_dir / f"{split}.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            counts[split] = len(records)
    return counts

def labels_from_bieos(chars: list[str], tags: list[str]) -> list[dict]:
    if len(chars) != len(tags) or any(len(char) != 1 for char in chars):
        raise ValueError("GeoETA requires one tag per character.")
    labels: list[dict] = []
    current_type: str | None = None
    current_start: int | None = None
    current_end: int | None = None

    def flush() -> None:
        nonlocal current_type, current_start, current_end
        if current_type is not None and current_start is not None and current_end is not None:
            labels.append({"start_idx": current_start, "end_idx": current_end, "type": current_type})
        current_type = None
        current_start = None
        current_end = None

    for idx, tag in enumerate(tags):
        if tag == "O" or not tag:
            flush()
            continue
        prefix, ent_type = tag.split("-", 1)
        if prefix in {"B", "S"}:
            flush()
            current_type = ent_type
            current_start = idx
            current_end = idx
            if prefix == "S":
                flush()
        elif prefix in {"I", "M", "E"}:
            if current_type != ent_type or current_start is None:
                flush()
                current_type = ent_type
                current_start = idx
            current_end = idx
            if prefix == "E":
                flush()
    flush()
    return labels

def convert_geoeta(source_zip: Path, out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    label_set: set[str] = set()
    counts: dict[str, int] = {}
    with zipfile.ZipFile(source_zip) as zf:
        for split in ["train", "dev", "test"]:
            records = []
            for line in zf.read(f"{split}.json").decode("utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                chars = obj["text"]
                labels = labels_from_bieos(chars, obj["label"])
                for ent in labels:
                    label_set.add(ent["type"])
                text = "".join(chars)
                records.append({"text": text, "labels": labels, "admin": build_admin_ids(len(text), labels)})
            (out_dir / f"{split}.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            counts[split] = len(records)
    labels = sorted(label_set)
    (out_dir / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    return counts

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cadd',type=Path,required=True)
    ap.add_argument('--geoeta',type=Path,required=True)
    ap.add_argument('--admin',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    by_level,max_len=load_admin_names(a.admin)
    for corpus in ('CADD', 'GeoETA'):
        destination = a.output / corpus
        if destination.exists() and any(destination.iterdir()):
            ap.error("Provide an empty destination for each public corpus.")
    convert_cadd(a.cadd,a.output/'CADD');convert_geoeta(a.geoeta,a.output/'GeoETA')
    for ds in ('CADD','GeoETA'):
        for split in ('train','dev','test'):
            path=a.output/ds/(split+'.json')
            rows=json.loads(path.read_text(encoding='utf-8'))
            for row in rows: row['admin']=build_prefix_admin_ids(row['text'],by_level,max_len)[0]
            path.write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
            print(ds,split,len(rows))
if __name__=='__main__':main()

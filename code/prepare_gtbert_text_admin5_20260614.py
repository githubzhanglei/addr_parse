from __future__ import annotations
import csv
from collections import Counter
from pathlib import Path
ADMIN_FILES = {1:'provinces.csv',2:'cities.csv',3:'areas.csv',4:'streets.csv',5:'villages.csv'}
def load_admin_names(admin_root: Path) -> tuple[dict[int, set[str]], dict[int, int]]:
    by_level: dict[int, set[str]] = {}
    max_len: dict[int, int] = {}
    for level, filename in ADMIN_FILES.items():
        names: set[str] = set()
        path = admin_root / filename
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = csv.DictReader(f)
            if not rows.fieldnames or rows.fieldnames.count("name") != 1:
                raise ValueError(f"Expected one name column in {filename}")
            for row in rows:
                name = (row.get("name") or "").strip()
                if len(name) > 1:
                    names.add(name)
        if not names:
            raise ValueError(f"No usable administrative names in {filename}")
        by_level[level] = names
        max_len[level] = max((len(name) for name in names), default=0)
    return by_level, max_len

def build_prefix_admin_ids(text: str, by_level: dict[int, set[str]], max_len: dict[int, int]) -> tuple[list[int], Counter[str]]:
    admin = [0] * len(text)
    cursor = 0
    hits: Counter[str] = Counter()
    for level in range(1, 6):
        best_end: int | None = None
        upper = min(len(text), cursor + max_len.get(level, 0))
        for end in range(upper, cursor + 1, -1):
            if text[cursor:end] in by_level[level]:
                best_end = end
                break
        if best_end is None:
            continue
        for idx in range(cursor, best_end):
            admin[idx] = level
        hits[str(level)] += 1
        cursor = best_end
    return admin, hits

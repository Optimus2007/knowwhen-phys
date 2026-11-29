"""Fail if any test item, or a near duplicate of one, appears in training data.

    python scripts/check_leakage.py                       # default training files
    python scripts/check_leakage.py data/adaption/*.jsonl # data returned by Adaption

Accepts .jsonl, .json, .csv and .parquet. Uses the first text column it finds
among prompt, instruction, question, enhanced_prompt, input. Also checks that
the test files still match bench/manifest.json and that no held out system
appears in training data. Exit code 1 on any problem.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gen.leakage import heldout_violation, load_test_items, near_duplicate_index, verify_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = [ROOT / "data/generated/sft.jsonl", ROOT / "data/generated/val.jsonl", ROOT / "data/generated/dpo.jsonl"]
TEXT_COLS = ["prompt", "instruction", "question", "enhanced_prompt", "input"]


def load_rows(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        with open(path) as f:
            return [json.loads(l) for l in f if l.strip()]
    if path.suffix == ".json":
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, list) else data.get("rows", [])
    import pandas as pd
    df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
    return df.to_dict("records")


def text_of(row):
    texts = [str(row[c]) for c in TEXT_COLS if c in row and row[c] is not None]
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    a = ap.parse_args()
    paths = [Path(p) for p in a.paths] or [p for p in DEFAULT if p.exists()]
    problems = verify_manifest()
    for p in problems:
        print("MANIFEST:", p)
    idx = near_duplicate_index(load_test_items())
    n_rows, leaks = 0, []
    for path in paths:
        for row in load_rows(path):
            n_rows += 1
            for t in text_of(row) or [""]:
                r = dict(row, prompt=t)
                hit = idx.find(r)
                if hit:
                    leaks.append((str(path), row.get("id", "?"), *hit))
                    break
                h = heldout_violation(r)
                if h:
                    leaks.append((str(path), row.get("id", "?"), "heldout", h))
                    break
    print(f"checked {n_rows} rows in {len(paths)} files against the frozen test set")
    for l in leaks[:20]:
        print("LEAK:", *l)
    if leaks:
        print(f"{len(leaks)} leaks found")
    if problems or leaks or not paths:
        if not paths:
            print("no training files found")
        sys.exit(1)
    print("OK: no leakage")


if __name__ == "__main__":
    main()

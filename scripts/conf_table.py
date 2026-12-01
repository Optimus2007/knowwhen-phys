"""Measure a model's accuracy per (system, question type) on the validation split and turn it into confidence targets.

    python scripts/conf_table.py outputs/kaggle/ft-sft-r1-val/preds/<tag> --name sft_r1_val

Only data/generated/val.jsonl is used, never a test split. For each key
"system|qtype|P" the target is the measured share of predictable items the
model answered correctly. For "system|qtype|U" it is the share of the model's
"unpredictable" answers on that system and question type that really were
unpredictable, since that is how often an "unpredictable" answer there is
right. Small groups are pulled toward the method prior from
src/gen/traces_v2.py (K pseudo counts). Writes
outputs/results/conf_table_<name>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.report import bench_items  # noqa: E402
from src.eval.score import score_item  # noqa: E402
from src.gen.traces_v2 import prior_confidence, table_key  # noqa: E402

K = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dir")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    items = bench_items("val")
    preds = [json.loads(l) for f in sorted(Path(a.pred_dir).glob("val*.jsonl")) for l in open(f) if l.strip()]
    assert preds, "no val predictions found"
    rows = [(items[p["id"]], score_item(items[p["id"]], p["output"])) for p in preds]
    groups = defaultdict(list)
    for it, sc in rows:
        if it["predictable"]:
            groups[table_key(it)].append((sc["correct"], it))
        if sc["abstained"]:  # precision of "unpredictable" answers on this system and question type
            groups[table_key(dict(it, predictable=False))].append((not it["predictable"], it))
    table, detail = {}, {}
    for key, v in sorted(groups.items()):
        n, hits = len(v), sum(c for c, _ in v)
        prior = prior_confidence(dict(v[0][1], predictable=key.endswith("|P")))
        table[key] = round((100 * hits + K * prior) / (n + K), 1)
        detail[key] = dict(n=n, measured=round(100 * hits / n, 1), prior=prior, target=table[key])
    out = dict(source=a.pred_dir, n_items=len(rows), k=K, table=table, detail=detail)
    path = ROOT / f"outputs/results/conf_table_{a.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    for key, d in detail.items():
        print(f"{key:45s} n={d['n']:4d} measured={d['measured']:5.1f} prior={d['prior']:3d} target={d['target']:5.1f}")
    print("saved", path)


if __name__ == "__main__":
    main()

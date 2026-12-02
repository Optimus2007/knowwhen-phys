"""Per item confidence targets from the sampling pass.

    python scripts/item_conf.py outputs/kaggle/sample-r4/preds/<tag> --name r4

Each pool item was answered K times with sampling. The target is the share of
correct answers, pulled toward the rate of its question type with weight K0:
(correct + K0 * type_rate) / (K + K0). For an unpredictable item "correct"
means it said "unpredictable". Writes outputs/results/item_conf_<name>.json
with id -> target and a summary of how much the targets spread inside a type.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dir")
    ap.add_argument("--name", required=True)
    ap.add_argument("--k0", type=float, default=4.0)
    a = ap.parse_args()
    items = bench_items("sft_pool")
    hits = defaultdict(list)
    for f in sorted(Path(a.pred_dir).glob("sft_pool*.jsonl")):
        for p in map(json.loads, open(f)):
            s = score_item(items[p["id"]], p["output"])
            hits[p["id"]].append(float(s["correct"]))
    by_type = defaultdict(list)
    for i, h in hits.items():
        it = items[i]
        by_type[(it["system"], it["qtype"], it["predictable"])] += h
    rate = {k: sum(v) / len(v) for k, v in by_type.items()}
    out, spread = {}, defaultdict(list)
    for i, h in hits.items():
        it = items[i]
        key = (it["system"], it["qtype"], it["predictable"])
        out[i] = round(100 * (sum(h) + a.k0 * rate[key]) / (len(h) + a.k0), 1)
        spread[key].append(sum(h) / len(h))
    summ = {f"{s}|{q}|{'P' if p else 'U'}": dict(n=len(v), type_rate=round(rate[(s, q, p)], 3),
                                                   items_all_right=sum(x == 1 for x in v), items_all_wrong=sum(x == 0 for x in v))
            for (s, q, p), v in sorted(spread.items())}
    dst = ROOT / f"outputs/results/item_conf_{a.name}.json"
    dst.write_text(json.dumps(dict(k0=a.k0, samples=max(map(len, hits.values())), targets=out, by_type=summ), indent=1))
    print(f"{len(out)} items -> {dst}")
    mixed = sum(v["n"] - v["items_all_right"] - v["items_all_wrong"] for v in summ.values())
    print(f"items with mixed samples (where per item targets add information): {mixed}")


if __name__ == "__main__":
    main()

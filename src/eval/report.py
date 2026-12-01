"""Score prediction files and print a results table with 95% bootstrap CIs.

    python -m src.eval.report outputs/preds/<tag> [more tags] [--md docs/RESULTS_TABLE.md]

Writes outputs/results/<tag>.json with every metric per split and per system.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.eval.metrics import METRICS, bootstrap, compute, arrays
from src.eval.score import score_item

ROOT = Path(__file__).resolve().parents[2]
SHOW = ["acc", "acc_pred", "abst_recall", "false_abst", "bal_acc", "ece", "brier", "aurc", "format_ok", "strict_json"]


def bench_items(split):
    path = ROOT / "data/generated/val.jsonl" if split == "val" else ROOT / "bench" / f"{split}.jsonl"
    return {d["id"]: d for d in map(json.loads, open(path))}


def score_dir(d: Path, B=1000):
    res = dict(tag=d.name, meta=json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {},
               splits={})
    files = defaultdict(list)  # test_id.jsonl or test_id.shard0.jsonl
    for f in sorted(d.glob("test_*.jsonl")):
        files[f.name.split(".")[0]].append(f)
    for split, fs in sorted(files.items()):
        items = bench_items(split)
        preds = [json.loads(l) for f in fs for l in open(f) if l.strip()]
        rows = [score_item(items[p["id"]], p["output"]) for p in preds]
        by_sys = defaultdict(list)
        for r in rows:
            by_sys[r["system"]].append(r)
        res["splits"][split] = dict(
            n=len(rows), n_unpredictable=sum(not r["predictable"] for r in rows),
            truncated=sum(p.get("truncated", False) for p in preds) / max(len(preds), 1),
            mean_output_tokens=sum(p.get("output_tokens", 0) for p in preds) / max(len(preds), 1),
            metrics=bootstrap(rows, B=B),
            per_system={s: {k: float(v) for k, v in compute(arrays(rs)).items()} | dict(n=len(rs))
                        for s, rs in sorted(by_sys.items())},
        )
    return res


def fmt(m, k):
    pt, lo, hi = m[k]
    if pt != pt:
        return "n/a"
    return f"{pt:.3f} [{lo:.3f}, {hi:.3f}]"


def table(results, keys=SHOW):
    lines = []
    for split in ["test_id", "test_ood_params", "test_ood_systems"]:
        rs = [r for r in results if split in r["splits"]]
        if not rs:
            continue
        lines.append(f"\n### {split}\n")
        lines.append("| run | n | " + " | ".join(keys) + " |")
        lines.append("|---|---|" + "---|" * len(keys))
        for r in rs:
            s = r["splits"][split]
            lines.append(f"| {r['tag']} | {s['n']} | " + " | ".join(fmt(s["metrics"], k) for k in keys) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--md", default=None)
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    out = ROOT / "outputs/results"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for d in map(Path, a.dirs):
        r = score_dir(d, a.B)
        (out / f"{d.name}.json").write_text(json.dumps(r, indent=1))
        results.append(r)
    t = table(results)
    print(t)
    if a.md:
        Path(a.md).write_text(t + "\n")


if __name__ == "__main__":
    main()

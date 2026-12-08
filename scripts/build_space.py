"""Build the Hugging Face Space folder (space/) from saved outputs. Uploads nothing.

    python scripts/build_space.py

Writes space/data/examples.json (the 900 test items every model was scored on,
with the base 4B output and the release output, run 6 in tool mode with the plain fallback and the plan line rule, both
scored; for tool answers the shown output is the whole transcript with the code and what it printed)
and space/data/metrics.json.
The Space itself is static: space/index.html, app.js and sim.js (the double pendulum
in the browser, checked against the scipy simulator).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_runs import BASE, CANDIDATES  # noqa: E402
from make_baselines import N_COMMON, RUNS, SPLITS, load_rows  # noqa: E402
from src.eval.metrics import arrays, compute  # noqa: E402
from src.tool.format import plan_rule  # noqa: E402
from src.eval.report import bench_items  # noqa: E402

OUT = ROOT / "space"


def outputs(d, split):
    keep = {f"{split}-{i:05d}" for i in range(N_COMMON)}
    return {p["id"]: p["output"] for f in sorted(d.glob(f"{split}*.jsonl")) for p in map(json.loads, open(f))
            if p["id"] in keep}


def reliability(rows, bins=10):
    a = arrays(rows)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(a["conf"], edges) - 1, 0, bins - 1)
    return [dict(conf=float(a["conf"][idx == b].mean()), acc=float(a["correct"][idx == b].mean()), n=int((idx == b).sum()))
            for b in range(bins) if (idx == b).any()]


def main():
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    base_dir, ft_dir = BASE[1], CANDIDATES["sft_r6_fallback_cap"][1]
    tool_dir = CANDIDATES["sft_r6_tool"][1]
    ex, rows_b, rows_f = [], [], []
    for s in SPLITS:
        items = bench_items(s)
        ob, of = outputs(base_dir, s), outputs(ft_dir, s)
        src = {p["id"]: p["source"] for f in sorted(ft_dir.glob(f"{s}*.jsonl")) for p in map(json.loads, open(f))}
        tr = {p["id"]: p["transcript"] for f in sorted(tool_dir.glob(f"{s}*.jsonl")) for p in map(json.loads, open(f))}
        rb, rf = load_rows(base_dir, s, N_COMMON)[0], load_rows(ft_dir, s, N_COMMON)[0]
        rows_b += rb
        rows_f += rf
        sb, sf = {r["id"]: r for r in rb}, {r["id"]: r for r in rf}
        for i in sorted(of):
            it = items[i]
            ex.append(dict(id=i, split=s, system=it["system"], qtype=it["qtype"], prompt=it["prompt"],
                           gold=it["gold"], predictable=it["predictable"], note=it.get("predictability_note", ""),
                           ens_min=it.get("ens_min"), ens_max=it.get("ens_max"),
                           base=dict(output=ob[i], answer=sb[i]["answer"], confidence=sb[i]["confidence"], correct=sb[i]["correct"]),
                           ft=dict(output=plan_rule(tr[i], tr[i]) if src[i] == "tool" else of[i], mode=src[i], answer=sf[i]["answer"],
                                   confidence=sf[i]["confidence"], correct=sf[i]["correct"])))
    metrics = dict(table=[], reliability=dict(base=reliability(rows_b), ft=reliability(rows_f)))
    named = [(lbl, d) for lbl, _, _, d in RUNS if lbl in ("Qwen3.5-4B zero shot", "Qwen3.5-9B zero shot")]
    for lbl, d in named + [("Previous release (run 5, plain)", CANDIDATES["sft_r5"][1]),
                           ("Run 6, tool mode with fallback, no confidence rule", CANDIDATES["sft_r6_fallback"][1]),
                           ("KnowWhen-Phys (run 6, tool mode with fallback and plan line rule)", ft_dir)]:
        rows = [r for s in SPLITS for r in load_rows(d, s, N_COMMON)[0]]
        metrics["table"].append(dict(model=lbl, **{k: float(v) for k, v in compute(arrays(rows)).items()}))
    json.dump(ex, open(OUT / "data/examples.json", "w"))
    json.dump(metrics, open(OUT / "data/metrics.json", "w"), indent=1)
    print(len(ex), "examples;", [(t["model"], round(t["ece"], 3), round(t["aurc"], 3)) for t in metrics["table"]])


if __name__ == "__main__":
    main()

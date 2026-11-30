"""Build the baseline table and plots from downloaded Kaggle predictions.

    python scripts/make_baselines.py

All runs are compared on the same items: the first 300 of each test split
(items are stratified by system). The 4B zero shot run also covers the full
1000 per split and gets its own table. Writes docs/BASELINES_TABLE.md and
docs/figures/*.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.eval.metrics import bootstrap  # noqa: E402
from src.eval.report import bench_items  # noqa: E402
from src.eval.score import score_item  # noqa: E402

K = ROOT / "outputs/kaggle"
RUNS = [  # (label, size, mode, prediction dir)
    ("Qwen3.5-0.8B zero shot", "0.8B", "zero", K / "base-b-v1/preds/Qwen3.5-0.8B__zero"),
    ("Qwen3.5-0.8B few shot", "0.8B", "few", K / "base-b-v1/preds/Qwen3.5-0.8B__few"),
    ("Qwen3.5-4B zero shot", "4B", "zero", K / "base-a/preds/Qwen3.5-4B__zero"),
    ("Qwen3.5-4B few shot", "4B", "few", K / "base-b2/preds/Qwen3.5-4B__few"),
    ("Qwen3.5-4B prompt only", "4B", "prompt", K / "base-b2/preds/Qwen3.5-4B__prompt"),
    ("Qwen3.5-9B zero shot", "9B", "zero", K / "base-c2/preds/Qwen3.5-9B__zero"),
]
SPLITS = ["test_id", "test_ood_params", "test_ood_systems"]
N_COMMON = 300
COLS = ["acc", "acc_pred", "abst_recall", "false_abst", "bal_acc", "ece", "aurc", "strict_json"]
NAMES = dict(acc="accuracy", acc_pred="acc. predictable", abst_recall="abstain recall",
             false_abst="false abstain", bal_acc="balanced acc.", ece="ECE", aurc="AURC",
             strict_json="valid JSON")
SIZE_COLOR = {"0.8B": "#257de0", "4B": "#f47230", "9B": "#00b894"}
SIZE_MARK = {"0.8B": "o", "4B": "s", "9B": "^"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load_rows(d, split, n=None):
    items = bench_items(split)
    keep = {f"{split}-{i:05d}" for i in range(n)} if n else None
    preds = [json.loads(l) for f in sorted(d.glob(f"{split}*.jsonl")) for l in open(f) if l.strip()]
    preds = [p for p in preds if keep is None or p["id"] in keep]
    rows = [score_item(items[p["id"]], p["output"]) for p in preds]
    forced = np.mean([p.get("forced", False) for p in preds])
    return rows, forced


def fmt(m):
    pt, lo, hi = m
    return "n/a" if pt != pt else f"{pt:.2f} ({lo:.2f} to {hi:.2f})"


def md_table(res, title_n):
    out = []
    for s in SPLITS:
        out += [f"\n### {s} ({title_n})\n", "| run | forced | " + " | ".join(NAMES[c] for c in COLS) + " |",
                "|---|---|" + "---|" * len(COLS)]
        for label, r in res.items():
            if s in r:
                m, forced = r[s]
                out.append(f"| {label} | {forced:.2f} | " + " | ".join(fmt(m[c]) for c in COLS) + " |")
    return "\n".join(out)


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def dot_plot(res, path):
    metrics = ["acc_pred", "abst_recall", "false_abst", "ece"]
    labels = list(res)
    fig, axes = plt.subplots(len(SPLITS), len(metrics), figsize=(12, 7.5), sharey=True)
    for i, s in enumerate(SPLITS):
        for j, k in enumerate(metrics):
            ax = axes[i, j]
            style(ax)
            for y, lab in enumerate(labels):
                size = next(r[1] for r in RUNS if r[0] == lab)
                pt, lo, hi = res[lab][s][0][k]
                ax.plot([lo, hi], [y, y], color=SIZE_COLOR[size], linewidth=2, solid_capstyle="round")
                ax.plot(pt, y, SIZE_MARK[size], color=SIZE_COLOR[size], markersize=7,
                        markeredgecolor="white", markeredgewidth=1.5)
            ax.set_xlim(-0.02, 1.02)
            ax.set_yticks(range(len(labels)), labels)
            ax.tick_params(labelleft=(j == 0))
            if i == 0:
                better = "lower is better" if k in ("false_abst", "ece") else "higher is better"
                ax.set_title(f"{NAMES[k]}\n({better})", fontsize=9, color=INK)
            if j == len(metrics) - 1:
                ax.text(1.04, 0.5, s, transform=ax.transAxes, rotation=270, va="center", fontsize=9, color=INK)
    axes[0, 0].invert_yaxis()  # shared y axis: invert once so the first run is on top
    fig.suptitle("Base model baselines on KnowWhen-Phys-Bench (300 items per split, 95% bootstrap CI)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def reliability(rows_by_label, path):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(0.62, 0.55, "perfect calibration", rotation=45, fontsize=8, color=INK2)
    bins = np.linspace(0, 1, 11)
    for lab, rows in rows_by_label.items():
        size = next(r[1] for r in RUNS if r[0] == lab)
        c = np.array([r["confidence"] for r in rows]) / 100
        y = np.array([r["correct"] for r in rows], float)
        idx = np.minimum((c * 10).astype(int), 9)
        xs, ys, ns = [], [], []
        for b in range(10):
            m = idx == b
            if m.sum() >= 10:
                xs.append(c[m].mean()); ys.append(y[m].mean()); ns.append(m.sum())
        ax.plot(xs, ys, color=SIZE_COLOR[size], linewidth=2)
        ax.scatter(xs, ys, s=[20 + 80 * n / len(rows) for n in ns], marker=SIZE_MARK[size],
                   color=SIZE_COLOR[size], edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(lab.replace("Qwen3.5-", ""), (xs[-1], ys[-1]), xytext=(-4, 8), textcoords="offset points",
                    fontsize=8, color=INK, ha="right")
    ax.set_xlim(0, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("stated confidence", fontsize=9, color=INK2)
    ax.set_ylabel("share of answers that were correct", fontsize=9, color=INK2)
    ax.set_title("Reliability, all three test splits pooled\n(bins with at least 10 answers; marker size = share of answers)",
                 fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    figs = ROOT / "docs/figures"
    figs.mkdir(parents=True, exist_ok=True)
    common, pooled = {}, {}
    for label, size, mode, d in RUNS:
        common[label] = {}
        pooled[label] = []
        for s in SPLITS:
            rows, forced = load_rows(d, s, N_COMMON)
            assert len(rows) == N_COMMON, (label, s, len(rows))
            common[label][s] = (bootstrap(rows, B=1000), forced)
            pooled[label] += rows
    full = {"Qwen3.5-4B zero shot": {}}
    for s in SPLITS:
        rows, forced = load_rows(RUNS[2][3], s)
        full["Qwen3.5-4B zero shot"][s] = (bootstrap(rows, B=1000), forced)
    text = ("<!-- generated by scripts/make_baselines.py -->\n\n## Same items for every run: first 300 per split\n"
            + md_table(common, "n = 300")
            + "\n\n## Full splits: 4B zero shot\n" + md_table(full, "n = 1000") + "\n")
    (ROOT / "docs/BASELINES_TABLE.md").write_text(text)
    dot_plot(common, figs / "baselines_dots.png")
    reliability({k: pooled[k] for k in ["Qwen3.5-0.8B zero shot", "Qwen3.5-4B zero shot", "Qwen3.5-9B zero shot"]},
                figs / "baselines_reliability.png")
    json.dump({k: {s: dict(metrics=v[0], forced=v[1]) for s, v in r.items()} for k, r in {**common}.items()},
              open(ROOT / "outputs/results/baselines_common.json", "w"), indent=1)
    print(text)


if __name__ == "__main__":
    main()

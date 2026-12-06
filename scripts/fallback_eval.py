"""Score the tool mode fallback rule: use the tool answer only if the code ran and the answer ends with a
valid JSON line, otherwise use a plain mode answer.

    python scripts/fallback_eval.py <tool preds dir> <plain preds dir> <split> [<plain preds dir 2>]
    python scripts/fallback_eval.py --write <tool preds dir> <plain preds dir> <out dir>

--write saves the combined answers for every split as a normal predictions folder, so the usual
scripts (compare_runs.py, runs_table.py) can score them.

The rule was written down (docs/EXPERIMENTS.md, 2026-12-06) before it was scored on val_ood_systems.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import arrays, compute  # noqa: E402
from src.eval.report import bench_items  # noqa: E402
from src.eval.score import parse, score_item  # noqa: E402

K = ["acc", "acc_pred", "abst_recall", "false_abst", "ece", "aurc", "strict_json"]


def load(d, split):
    return {p["id"]: p for f in sorted(glob.glob(f"{d}/{split}*.jsonl")) for p in map(json.loads, open(f))}


def use_tool(p):
    return bool(p["ran"] and p["run_ok"] and parse(p["output"])["strict_json"])


def write(tool_dir, plain_dir, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits = sorted({Path(f).name.split(".")[0] for f in glob.glob(f"{tool_dir}/*.jsonl")})
    for split in splits:
        tool, plain = load(tool_dir, split), load(plain_dir, split)
        with open(out / f"{split}.jsonl", "w") as f:
            for i in sorted(tool):
                t = use_tool(tool[i])
                src = tool[i] if t else plain[i]
                f.write(json.dumps(dict(id=i, sample=0, output=src["output"], source="tool" if t else "plain",
                                        truncated=src.get("truncated", False))) + "\n")
        print(split, len(tool))
    (out / "meta.json").write_text(json.dumps(dict(rule="tool answer if the code ran and the answer has a valid JSON "
                                                        "line, else the plain answer", tool=str(tool_dir),
                                                   plain=str(plain_dir)), indent=1))


def main():
    if sys.argv[1] == "--write":
        return write(*sys.argv[2:5])
    tool_dir, plain_dir, split = sys.argv[1:4]
    items = bench_items(split)
    tool, plain = load(tool_dir, split), load(plain_dir, split)
    others = {Path(d).name: load(d, split) for d in sys.argv[4:]}
    ids = sorted(tool)
    rows = {"plain": [score_item(items[i], plain[i]["output"]) for i in ids],
            "tool": [score_item(items[i], tool[i]["output"]) for i in ids],
            "fallback": [score_item(items[i], tool[i]["output"] if use_tool(tool[i]) else plain[i]["output"]) for i in ids]}
    for name, o in others.items():
        rows[f"plain {name}"] = [score_item(items[i], o[i]["output"]) for i in ids]
    print(f"{split}: n {len(ids)}, unpredictable {sum(not items[i]['predictable'] for i in ids)}, "
          f"tool answer used on {sum(use_tool(tool[i]) for i in ids)}")
    for name, r in rows.items():
        m = compute(arrays(r))
        print(f"  {name:28s}" + " ".join(f"{k} {m[k]:.3f}" for k in K))


if __name__ == "__main__":
    main()

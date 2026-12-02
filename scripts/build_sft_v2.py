"""Build the version 2 SFT set: same 20,000 prompts as sft_train_v1, version 2 completions.

    python scripts/build_sft_v2.py [--conf-table outputs/results/conf_table_sft_r1_val.json]

Prompts (including the 4,317 Adaption rephrased ones) are kept exactly. Each
completion is rebuilt with src/gen/traces_v2.py from the stored simulator row,
so answers never change. Writes data/adaption/sft_train_v2.jsonl and prints a
summary.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.score import parse  # noqa: E402
from src.gen.steps import BUILDERS, stepped_core  # noqa: E402
from src.gen.traces_v2 import CLAIMS, rewrite  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default=str(ROOT / "data/adaption/sft_train_v1.jsonl"))
    ap.add_argument("--source", default=str(ROOT / "data/generated/sft.jsonl"))
    ap.add_argument("--conf-table", default=None)
    ap.add_argument("--out", default=str(ROOT / "data/adaption/sft_train_v2.jsonl"))
    ap.add_argument("--steps", action="store_true", help="version 3: written out arithmetic for closed form questions")
    ap.add_argument("--stepped-prior", type=float, default=75.0,
                    help="confidence for newly stepped question types, whose measured accuracy is from the unstepped model")
    ap.add_argument("--new-steps", nargs="*", default=None,
                    help="system|qtype keys whose steps are new in this version (default: every stepped type)")
    a = ap.parse_args()
    table = json.loads(Path(a.conf_table).read_text())["table"] if a.conf_table else None
    if a.steps and table is not None:
        table = dict(table)
        for key in (a.new_steps if a.new_steps is not None else [f"{s}|{q}" for s, q in BUILDERS]):
            table[f"{key}|P"] = a.stepped_prior
    src = {r["id"]: r for r in map(json.loads, open(a.source))}
    out, conf, claims, stepped = [], Counter(), 0, 0
    for v1 in map(json.loads, open(a.v1)):
        s = src[v1["id"]]
        new = rewrite(s, table, steps=a.steps)
        stepped += bool(a.steps and stepped_core(s))
        p_old, p_new = parse(s["response"]), parse(new["response"])
        assert p_new["strict_json"] and p_new["answer"] == p_old["answer"], v1["id"]
        claims += bool(CLAIMS.search(new["reasoning"]))
        conf[new["confidence"]] += 1
        out.append(dict(id=v1["id"], prompt=v1["prompt"], completion=new["response"], source=v1["source"]))
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in out))
    summary = dict(rows=len(out), conf_table=a.conf_table, steps=a.steps, stepped_rows=stepped,
                   stepped_prior=a.stepped_prior if a.steps else None, leftover_claims=claims,
                   unpredictable=sum(parse(r["completion"])["answer"] == "unpredictable" for r in out),
                   confidence_counts=dict(sorted(conf.items())))
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

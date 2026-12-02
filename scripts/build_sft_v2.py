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
from src.gen.approx import approx  # noqa: E402
from src.gen.traces_v2 import CLAIMS, approx_confidence_table, rewrite  # noqa: E402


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
    ap.add_argument("--extra", default=None, help="extra rows to append, e.g. data/generated/sft_extra.jsonl")
    ap.add_argument("--approx", action="store_true",
                    help="version 5: hand approximations for questions without a closed form, answer = approximation")
    a = ap.parse_args()
    table = json.loads(Path(a.conf_table).read_text())["table"] if a.conf_table else None
    if a.steps and table is not None:
        table = dict(table)
        for key in (a.new_steps if a.new_steps is not None else [f"{s}|{q}" for s, q in BUILDERS]):
            table[f"{key}|P"] = a.stepped_prior
    src = {r["id"]: r for r in map(json.loads, open(a.source))}
    approx_table = approx_confidence_table(src.values()) if a.approx else None
    if approx_table:
        Path(a.out).with_suffix(".approx_table.json").write_text(json.dumps(approx_table, indent=1, sort_keys=True))
    out, conf, claims, stepped, changed = [], Counter(), 0, 0, 0
    for v1 in map(json.loads, open(a.v1)):
        s = src[v1["id"]]
        new = rewrite(s, table, steps=a.steps, approx_table=approx_table)
        changed += new["answer_changed"]
        stepped += bool(a.steps and stepped_core(s))
        p_old, p_new = parse(s["response"]), parse(new["response"])
        assert p_new["strict_json"], v1["id"]
        assert new["answer_changed"] or p_new["answer"] == p_old["answer"], v1["id"]
        claims += bool(CLAIMS.search(new["reasoning"]))
        conf[new["confidence"]] += 1
        out.append(dict(id=v1["id"], prompt=v1["prompt"], completion=new["response"], source=v1["source"]))
    if a.extra:
        for s in map(json.loads, open(a.extra)):
            new = rewrite(s, table, steps=a.steps, approx_table=approx_table)
            assert parse(new["response"])["strict_json"], s["id"]
            claims += bool(CLAIMS.search(new["reasoning"]))
            conf[new["confidence"]] += 1
            out.append(dict(id=s["id"], prompt=s["prompt"], completion=new["response"], source="extra_system"))
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in out))
    summary = dict(rows=len(out), extra=a.extra, conf_table=a.conf_table, steps=a.steps, stepped_rows=stepped,
                   stepped_prior=a.stepped_prior if a.steps else None, approx=a.approx,
                   approx_rows=sum(1 for s in src.values() if a.approx and approx(s)), answers_changed=changed,
                   leftover_claims=claims,
                   unpredictable=sum(parse(r["completion"])["answer"] == "unpredictable" for r in out),
                   confidence_counts=dict(sorted(conf.items())))
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

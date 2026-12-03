"""Run every gold tool program on generated items and compare with the generator's gold.

    python scripts/check_programs.py                 # all val items, writes docs/results/program_check.md
    python scripts/check_programs.py --n 100         # first 100 items only
    python scripts/check_programs.py --split sft --n 300

Checks two things per item: the nominal answer is within the item's scoring tolerance of the
reference value (same yes/no for yes/no items), and the program's own 8 start nudge check gives
the same predictable or unpredictable label as the generator. Uses val and training splits only.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tool.programs import program  # noqa: E402
from src.tool.sandbox import run  # noqa: E402


def check(it):
    code = program(it)
    r = run(code, timeout=120)
    if not r.ok:
        return dict(id=it["id"], g=(it["system"], it["qtype"]), status="error", error=r.error)
    m = re.search(r"RESULT (\{.*\})", r.stdout)
    if not m:
        return dict(id=it["id"], g=(it["system"], it["qtype"]), status="error", error="no RESULT line")
    res = json.loads(m.group(1))
    ref, ans = it["reference_value"], res["answer"]
    if it["kind"] == "bool":
        ans_ok = ans is not None and bool(ans) == bool(ref)
    elif ans is None or ref is None:
        ans_ok = ans is None and ref is None
    else:
        d = abs(ans - ref)
        if it.get("periodic"):
            p = it["periodic"]
            d = abs((d + p / 2) % p - p / 2)
        ans_ok = d <= 0.5 * (it["tol"] if it["tol"] is not None else 0.05 * abs(ref))
    pred = res.get("predictable")
    label_ok = (pred is False) == (not it["predictable"])
    return dict(id=it["id"], g=(it["system"], it["qtype"]), status="ok", ans_ok=ans_ok, label_ok=label_ok,
                gold_pred=bool(it["predictable"]), prog_pred=pred, ans=ans, ref=ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "sft", "dpo", "dpo_abstain"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    items = [json.loads(line) for line in open(ROOT / f"data/generated/{a.split}.jsonl")]
    items = [it for it in items if it["system"] in
             {"pendulum", "driven_pendulum", "spring", "projectile", "cartpole", "orbit", "rocket"}][: a.n]
    with Pool() as pool:
        res = pool.map(check, items, chunksize=2)
    by = collections.defaultdict(list)
    for r in res:
        by[r["g"]].append(r)
    lines = [f"# Gold program check ({a.split}, {len(items)} items)\n",
             "Written by `scripts/check_programs.py`. Answer ok: the nominal answer is within half the scoring "
             "tolerance of the generator's reference (same answer for yes/no). Label ok: the program's own 8 start "
             "nudge check agrees with the generator's predictable or unpredictable label.\n",
             "| group | items | errors | answer ok (predictable items) | label ok | unpredictable: gold / program |",
             "|---|---|---|---|---|---|"]
    tot = collections.Counter()
    for g, rs in sorted(by.items()):
        ok = [r for r in rs if r["status"] == "ok"]
        pr = [r for r in ok if r["gold_pred"]]
        a_ok = sum(r["ans_ok"] for r in pr)
        l_ok = sum(r["label_ok"] for r in ok)
        gu = sum(not r["gold_pred"] for r in ok)
        pu = sum(r["prog_pred"] is False for r in ok)
        lines.append(f"| {g[0]} / {g[1]} | {len(rs)} | {len(rs) - len(ok)} | {a_ok} / {len(pr)} | {l_ok} / {len(ok)} | {gu} / {pu} |")
        tot.update(n=len(rs), err=len(rs) - len(ok), a_ok=a_ok, pr=len(pr), l_ok=l_ok, ok=len(ok), gu=gu, pu=pu)
    lines.append(f"| **all** | {tot['n']} | {tot['err']} | {tot['a_ok']} / {tot['pr']} | {tot['l_ok']} / {tot['ok']} | {tot['gu']} / {tot['pu']} |")
    errs = [r for r in res if r["status"] == "error"]
    if errs:
        lines.append("\nFirst errors:\n")
        lines += [f"* {r['id']} {r['g']}: `{r['error'][-200:]}`" for r in errs[:8]]
    bad = [r for r in res if r["status"] == "ok" and r["gold_pred"] and not r["ans_ok"]]
    if bad:
        lines.append("\nFirst answer mismatches:\n")
        lines += [f"* {r['id']} {r['g']}: program {r['ans']}, gold {r['ref']}" for r in bad[:8]]
    text = "\n".join(lines) + "\n"
    print(text)
    out = Path(a.out) if a.out else (ROOT / "docs/results/program_check.md" if a.split == "val" and a.n is None else None)
    if out:
        out.write_text(text)


if __name__ == "__main__":
    main()

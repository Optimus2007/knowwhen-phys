"""Build preference pairs for an alignment run (SFT on chosen, then DPO).

    python scripts/build_dpo.py --conf-table outputs/results/conf_table_sft_r4_val.json

Why: SFT runs 3 and 4 had the same unpredictable rows, yet abstain recall on
val went from 0.75 to 0.28. The choice between an answer and "unpredictable"
is close to a tie for the model, and SFT does not pin it down. Pairs that
differ only in that choice give a direct signal. Three kinds of pair:

* abstain: unpredictable item. Chosen says "unpredictable"; rejected has the
  same working but claims the motion is regular and gives the nominal value.
* commit: predictable item. Chosen gives the answer; rejected has the same
  working but gives up with "unpredictable".
* conf: predictable item, same text and answer, only the confidence differs.
  Chosen has the measured target, rejected is 40 points off (LoVeC style), so
  plain DPO does not push confidence up.

Prompts come from the dpo and dpo_abstain splits, which no SFT run has
trained on and which were checked against the test sets for near duplicates.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.score import parse  # noqa: E402
from src.gen.render import response  # noqa: E402
from src.gen.spec import sig  # noqa: E402
from src.gen.approx import approx  # noqa: E402
from src.gen.traces_v2 import ESTIMATE, UNPRED_END, approx_confidence_table, cue_sentence, rewrite  # noqa: E402

REGULAR = "Small errors in the start should stay small over this horizon, so I can give a number."
GIVE_UP = "This could be sensitive to small errors in the start, so I will not give a number."


def core_of(r, reasoning):
    out = reasoning
    for s in (cue_sentence(r), UNPRED_END, ESTIMATE):
        if s:
            out = out.replace(s, "")
    return " ".join(out.split())


def nominal_answer(r):
    v = r["reference_value"]
    if r["kind"] == "bool":
        return "yes" if v else "no"
    return sig(float(v), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpo", default=str(ROOT / "data/generated/dpo.jsonl"))
    ap.add_argument("--abstain", default=str(ROOT / "data/generated/dpo_abstain.jsonl"))
    ap.add_argument("--sft-source", default=str(ROOT / "data/generated/sft.jsonl"), help="for the approximation table")
    ap.add_argument("--conf-table", required=True)
    ap.add_argument("--commit-share", type=float, default=0.16,
                    help="share of predictable items used as commit pairs; about as many commit as abstain pairs, "
                         "since run 4 already abstains too little")
    ap.add_argument("--exclude", default=str(ROOT / "data/adaption/sft_train_v5.jsonl"), help="drop prompts already in this SFT set")
    ap.add_argument("--out", default=str(ROOT / "data/adaption/dpo_pairs_v1.jsonl"))
    ap.add_argument("--item-conf", default=None, help="outputs/results/item_conf_<name>.json from scripts/item_conf.py")
    ap.add_argument("--approx-measured", default=None,
                    help="conf table whose measured accuracy rescales the approximation confidences, e.g. sft_r5 on val")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    table = json.loads(Path(a.conf_table).read_text())["table"]
    out, kinds = [], Counter()
    approx_table = approx_confidence_table(map(json.loads, open(a.sft_source)))
    if a.approx_measured:
        # SFT run 5 showed the model carries out the approximations far less often than the 0.85 execution factor
        # assumed, so scale each type's bins to the measured accuracy of that type (keeping the order of the bins)
        meas = json.loads(Path(a.approx_measured).read_text())["table"]
        types = {k.rsplit("|", 1)[0] for k in approx_table}
        for ty in types:
            keys = [k for k in approx_table if k.startswith(ty + "|b")]
            mean = sum(approx_table[k] for k in keys) / len(keys)
            if ty in meas and mean > 0:
                for k in keys:
                    approx_table[k] = max(5.0, min(95.0, approx_table[k] * meas[ty] / mean))
        kinds["approx_rescaled_types"] = len(types)
    item_conf = json.loads(Path(a.item_conf).read_text())["targets"] if a.item_conf else {}


    def add(r, kind, chosen, rejected):
        pc, pr = parse(chosen), parse(rejected)
        assert pc["strict_json"] and pr["strict_json"], r["id"]
        assert chosen != rejected, r["id"]
        out.append(dict(id=r["id"], kind=kind, system=r["system"], qtype=r["qtype"], prompt=r["prompt"],
                        chosen=chosen, rejected=rejected))
        kinds[kind] += 1

    def pair(r, mode):
        new = rewrite(r, table, steps=True, approx_table=approx_table)
        # measured on this very item by the sampling pass; skipped where the trace is now an approximation,
        # because the sampled model answered those with the old exact style trace
        if r["predictable"] and r["id"] in item_conf and approx(r) is None:
            c = int(5 * round(max(5.0, min(95.0, item_conf[r["id"]])) / 5))
            ans = parse(new["response"])["answer"]
            ans = ("yes" if ans else "no") if isinstance(ans, bool) else ans
            new = dict(new, confidence=c, response=response(new["reasoning"], ans, r["units"], c))
            kinds["item_conf_used"] += 1
        core = core_of(r, new["reasoning"])
        if not r["predictable"]:
            rej_conf = rng.choice([60, 70, 80, 90])
            rej = response(f"{core} {REGULAR} My estimate is {nominal_answer(r)}.", nominal_answer(r), r["units"], rej_conf)
            add(r, "abstain", new["response"], rej)
        elif mode == "commit":
            core = " ".join(re.sub(r"(?:My estimate is|I expect it to be) .*?\.(?=\s|$)", "", core).split())  # drop the number it gives up on
            add(r, "commit", new["response"], response(f"{core} {GIVE_UP} {UNPRED_END}", "unpredictable", "", 70))
        else:
            c = new["confidence"]
            off = c - 40 if c >= 50 else c + 40
            off = max(5, min(95, off))
            ans = parse(new["response"])["answer"]
            ans = ("yes" if ans else "no") if isinstance(ans, bool) else ans
            add(r, "conf", new["response"], response(new["reasoning"], ans, r["units"], off))

    seen = {json.loads(l)["prompt"] for l in open(a.exclude)} if Path(a.exclude).exists() else set()
    for path in (a.abstain, a.dpo):
        for r in map(json.loads, open(path)):
            if r["prompt"] in seen:
                kinds["skipped_in_sft"] += 1
                continue
            pair(r, "commit" if rng.random() < a.commit_share else "conf")

    rng.shuffle(out)
    Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in out))
    summary = dict(pairs=len(out), kinds=dict(kinds), commit_share=a.commit_share, conf_table=a.conf_table,
                   by_system=dict(Counter(x["system"] for x in out)))
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

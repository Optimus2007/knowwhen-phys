"""Build the version 7 SFT set: version 6 plus honest tool rows for systems without a tested program.

    python scripts/build_sft_v7.py --preds <run 6 tool mode preds on sft_extra>

Run 6 in tool mode is right on the 7 systems it has programs for, but on new systems its own code
runs and gives a wrong answer most of the time while it still says about 80. To teach it what its
improvised code is worth, I ran run 6 in tool mode (greedy) on sft_extra items. Those are the two
extra training systems (duffing, elastic pendulum) that have no program in src/tool/programs.py and
are not in any test split.

For every transcript where the code ran and the answer has a valid JSON line, the row keeps the
model's own plan, code, output and sentence, adds one sentence saying there is no tested program
for this system, and sets the confidence to the hit rate run 6 actually had on these transcripts,
measured separately for "unpredictable" answers and for numbers or yes/no. Right and wrong
transcripts get the same confidence, because the model cannot tell them apart from the inside.

Free, CPU only, uploads nothing. Run scripts/check_leakage.py on the output.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.score import parse, score_item  # noqa: E402
from src.tool.format import TOOL_HINT  # noqa: E402

CAVEAT = ("I do not have a tested program for this kind of system, so my equations or setup could be wrong, "
          "and I lower my confidence for that.")


def load_preds(d):
    rows = {}
    for f in sorted(glob.glob(f"{d}/sft_extra*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            rows[r["id"]] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--v6", default=str(ROOT / "data/adaption/sft_train_v6.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/adaption/sft_train_v7.jsonl"))
    ap.add_argument("--repeat", type=int, default=3, help="copies of each new row (289 rows alone are 1%% of the set)")
    a = ap.parse_args()

    items = {r["id"]: r for r in map(json.loads, open(ROOT / "data/generated/sft_extra.jsonl"))}
    preds = load_preds(a.preds)
    stats = collections.Counter()
    usable = []
    for pid, p in preds.items():
        it = items[p["id"]]
        pr = parse(p["output"])
        if not (p.get("ran") and p.get("run_ok") and pr["strict_json"]):
            stats["not usable (no code, code failed or bad JSON)"] += 1
            continue
        s = score_item(it, p["output"])
        cls = "abstain" if pr["answer"] == "unpredictable" else "answer"
        usable.append((it, p, pr, cls, bool(s["correct"])))
        stats[f"usable {it['system']} {cls} {'right' if s['correct'] else 'wrong'}"] += 1

    hit = {}
    for cls in ("abstain", "answer"):
        xs = [c for *_, k, c in usable if k == cls]
        hit[cls] = (sum(xs) / len(xs)) if xs else None
    conf = {k: int(round(100 * v / 5) * 5) if v is not None else None for k, v in hit.items()}
    conf = {k: min(max(v, 5), 90) if v is not None else None for k, v in conf.items()}

    new = []
    for it, p, pr, cls, _ in usable:
        body, last = p["transcript"].strip().rsplit("\n", 1)
        try:
            obj = json.loads(last)
        except json.JSONDecodeError:
            stats["JSON not on the last line"] += 1
            continue
        line = json.dumps(dict(obj, confidence=conf[cls]), ensure_ascii=False)
        text = f"{body}\n{CAVEAT}\n{line}"
        q = parse(text)
        assert q["strict_json"] and q["confidence"] == conf[cls], it["id"]
        new.append(dict(id=it["id"], prompt=it["prompt"] + TOOL_HINT, completion=text, source="tool_selfcheck"))

    out = [json.loads(line) for line in open(a.v6)] + new * a.repeat
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in out))
    summary = dict(rows=len(out), added=len(new), repeat=a.repeat, preds=len(preds), hit_rate=hit, confidence=conf,
                   stats=dict(sorted(stats.items())))
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

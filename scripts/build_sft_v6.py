"""Build the version 6 SFT set from version 5. Free, CPU only, uploads nothing.

    python scripts/build_sft_v6.py [--tool-per-type 140]

1. Plain rows: every version 5 row is kept. For pendulum angle and orbit time, period and
   apoapsis questions, the old predictability sentence is replaced by the computed risk chain in
   src/gen/cues_v6.py and the confidence by the band's measured share.
2. Tool rows: items from the dpo split (training systems only, a different seed range from sft)
   get the tool mode prompt (src/tool/format.py) and a completion with the gold program from
   src/tool/programs.py, its real sandbox output and the JSON line. Rows where the program's
   answer or label disagrees with the generator are dropped.

Writes data/adaption/sft_train_v6.jsonl and a summary. Run scripts/check_leakage.py on it after.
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

from src.eval.score import parse  # noqa: E402
from src.gen.cues_v6 import confidence_v6, risk  # noqa: E402
from src.gen.render import json_line  # noqa: E402
from src.gen.traces_v2 import cue_sentence  # noqa: E402
from src.tool.format import TOOL_HINT, completion  # noqa: E402
from src.tool.programs import program  # noqa: E402
from src.tool.sandbox import run  # noqa: E402

TRAIN = {"pendulum", "driven_pendulum", "spring", "projectile", "cartpole", "orbit", "rocket"}
PLAN = {
    "pendulum": "I write the pendulum's equation of motion (or its energy formula) as code and let check() test 0.1% changes in the start.",
    "driven_pendulum": "The driven pendulum has no closed form, so I integrate it in code and let check() test 0.1% changes in the start.",
    "spring": "The spring and damper equation has an exact solution, which I code up, and check() tests 0.1% changes in the start.",
    "projectile": "Quadratic drag has no closed form, so I integrate the flight in code until it lands and let check() test 0.1% changes.",
    "cartpole": "I integrate the CartPole equations in code and let check() test 0.1% changes in the start.",
    "orbit": "I use the orbital elements and Kepler's equation in code, and check() tests 0.1% changes in the start.",
    "rocket": "I integrate the burn and the coast in code, with drag and gravity falling off with height.",
}


def tool_row(it):
    code = program(it)
    r = run(code, timeout=120)
    if not r.ok:
        return None, "error"
    m = re.search(r"RESULT (\{.*\})", r.stdout)
    if not m:
        return None, "no result"
    res = json.loads(m.group(1))
    pred = res.get("predictable")
    if (pred is False) != (not it["predictable"]):
        return None, "label disagrees"
    if it["predictable"]:
        ref, ans = it["reference_value"], res["answer"]
        if it["kind"] == "bool":
            if bool(ans) != bool(ref):
                return None, "answer disagrees"
        else:
            d = abs(ans - ref)
            if it.get("periodic"):
                d = abs((d + it["periodic"] / 2) % it["periodic"] - it["periodic"] / 2)
            if d > 0.5 * it["tol"]:
                return None, "answer disagrees"
    text = completion(PLAN[it["system"]], code, r.stdout, res, it["kind"], it["units"])
    p = parse(text)
    if not p["strict_json"]:
        return None, "bad json"
    return dict(id=it["id"], prompt=it["prompt"] + TOOL_HINT, completion=text, source="tool"), "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v5", default=str(ROOT / "data/adaption/sft_train_v5.jsonl"))
    ap.add_argument("--tool-per-type", type=int, default=140)
    ap.add_argument("--out", default=str(ROOT / "data/adaption/sft_train_v6.jsonl"))
    a = ap.parse_args()

    src = {}
    for name in ("sft", "sft_extra"):
        for line in open(ROOT / f"data/generated/{name}.jsonl"):
            r = json.loads(line)
            src[r["id"]] = r
    stats = collections.Counter()
    out = []
    for row in map(json.loads, open(a.v5)):
        s = src[row["id"]]
        rk = risk(s)
        if rk is None:
            out.append(row)
            continue
        g, R, sentence, band, share = rk
        old = cue_sentence(s)
        body, last = row["completion"].rsplit("\n", 1)
        if old not in body:
            stats["cue not found"] += 1
            out.append(row)
            continue
        old_json = json.loads(last)
        conf = confidence_v6(s, old_json["confidence"], share)
        body = body.replace(old, sentence)
        new = body + "\n" + json_line(old_json["answer"], old_json.get("units", ""), conf)
        assert parse(new)["strict_json"], row["id"]
        out.append(dict(row, completion=new))
        stats[f"rewritten {g} band{band}"] += 1

    dpo = [json.loads(line) for line in open(ROOT / "data/generated/dpo.jsonl")]
    by = collections.defaultdict(list)
    for it in dpo:
        if it["system"] in TRAIN:
            by[(it["system"], it["qtype"])].append(it)
    pick = []
    for k in sorted(by):
        items = by[k]
        unp = [i for i in items if not i["predictable"]]
        pr = [i for i in items if i["predictable"]]
        # keep up to half unpredictable where the type has them, so the code check is seen doing its job
        n_u = min(len(unp), a.tool_per_type // 2)
        pick += unp[:n_u] + pr[: a.tool_per_type - n_u]
    with Pool() as pool:
        res = pool.map(tool_row, pick, chunksize=2)
    tool = [r for r, st in res if r is not None]
    stats.update(f"tool {st}" for _, st in res)
    out += tool

    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in out))
    summary = dict(rows=len(out), plain=len(out) - len(tool), tool=len(tool),
                   tool_unpredictable=sum(parse(r["completion"])["answer"] == "unpredictable" for r in tool),
                   unpredictable=sum(parse(r["completion"])["answer"] == "unpredictable" for r in out),
                   stats=dict(sorted(stats.items())))
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

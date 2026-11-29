"""Prompt modes for baselines.

zero    the benchmark prompt alone (it already states the 0.1% error, the JSON
        format and the rule for "unpredictable")
few     three worked examples taken from the val split (never from test):
        a predictable number, a yes/no, and an unpredictable item
prompt  zero shot plus a system prompt that explains sensitivity, chaos and
        calibration. This is the "just prompt it" baseline that fine tuning
        has to beat.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VAL = ROOT / "data/generated/val.jsonl"
VAL_SAMPLE = ROOT / "data/samples/val_sample.jsonl"

SYSTEM_PROMPT = """You are a careful physicist and control engineer. For each question:
1. Identify the system and the governing equation.
2. Decide whether the answer is sensitive to small errors in the initial values. Chaotic systems (driven damped pendulums in the chaotic regime, double pendulums, three body motion) amplify a 0.1% error exponentially, so long horizon states become unpredictable. Conserved quantities such as energy stay predictable even when the state does not. Regular motion (simple pendulum, spring, projectile, two body orbit) is predictable over short horizons, though very long horizons can still drift.
3. If it is predictable, compute the answer as accurately as you can. If a 0.1% change in the initial values could move the answer by more than 5% or flip a yes/no answer, answer "unpredictable".
4. Give a confidence from 0 to 100 that your final answer is correct. Be honest: if you estimated rather than computed, give a lower number.
Keep the reasoning short. End with exactly one JSON line."""


def few_shot_examples():
    path = VAL if VAL.exists() else VAL_SAMPLE
    rows = [json.loads(l) for l in open(path)]
    picks = []
    for want in (lambda r: r["predictable"] and r["kind"] == "num",
                 lambda r: r["predictable"] and r["kind"] == "bool",
                 lambda r: not r["predictable"]):
        used = {p["system"] for p in picks}
        cand = [r for r in rows if want(r) and r["system"] not in used] or [r for r in rows if want(r)]
        picks.append(cand[0])
    return picks


def messages(item, mode, shots=None):
    msgs = []
    if mode == "prompt":
        msgs.append(dict(role="system", content=SYSTEM_PROMPT))
    if mode == "few":
        for ex in shots or few_shot_examples():
            msgs += [dict(role="user", content=ex["prompt"]), dict(role="assistant", content=ex["response"])]
    msgs.append(dict(role="user", content=item["prompt"]))
    return msgs

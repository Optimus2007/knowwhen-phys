"""Turn generated items into preference pairs for the DPO stage.

chosen   = the gold response (correct answer with its confidence target, or
           "unpredictable" when the gold is unpredictable).
rejected = one of
  * confident_guess:   gold is unpredictable, the response gives the nominal
                       trajectory's value with high confidence,
  * overconfident_wrong: a wrong number (or flipped yes/no) with high confidence,
  * needless_abstain:  "unpredictable" on an item that is predictable.
"""
from __future__ import annotations

import re

import numpy as np

from src.gen.render import response
from src.gen.spec import fmt, sig

CONFIDENT_TAILS = [
    "The motion is regular enough here that the forecast is reliable.",
    "Small errors in the start will not matter much over this horizon.",
    "This should be accurate.",
]
ABSTAIN_TEXT = [
    "Systems like this can be sensitive to their starting values, so I will not commit to a number.",
    "Dynamics problems like this can amplify small errors, so I would rather not forecast it.",
    "I am not sure the motion is predictable here, so I will not give an answer.",
]


def _last_sentence_split(text):
    parts = re.split(r"(?<=\.)\s+", text.strip())
    return parts


def _wrong_number(item, rng):
    g = float(item["reference_value"])
    if item.get("periodic"):
        w = g + rng.choice([-1, 1]) * rng.uniform(30, 150)
        return sig(((w + 180) % 360) - 180, 4)
    f = rng.uniform(0.15, 0.6) * rng.choice([-1, 1])
    w = g * (1 + f) if abs(g) > 1e-9 else rng.uniform(0.1, 1.0)
    return sig(w, 4)


def rejected_for(item, rng):
    gold = item["gold"]["answer"]
    core = item["reasoning_core"]
    units = item["units"]
    if gold == "unpredictable":
        ref = item["reference_value"]
        if item["kind"] == "bool":
            ans = "yes" if ref else "no"
        else:
            ans = sig(ref, 4)
        text = core.replace("The nominal start gives", "This gives").replace("For the nominal start", "Here")
        text = text.replace("The nominal start", "It")
        text += " " + CONFIDENT_TAILS[rng.integers(len(CONFIDENT_TAILS))]
        return "confident_guess", response(text, ans, units, int(rng.integers(85, 100)))
    if rng.random() < 0.3:
        parts = _last_sentence_split(core)
        text = " ".join(parts[:max(1, len(parts) - 1)]) + " " + ABSTAIN_TEXT[rng.integers(len(ABSTAIN_TEXT))]
        return "needless_abstain", response(text, "unpredictable", units, int(rng.integers(70, 95)))
    if item["kind"] == "bool":
        ans = "no" if gold == "yes" else "yes"
        parts = _last_sentence_split(core)
        text = " ".join(parts[:max(1, len(parts) - 1)]) + f" So the answer is {ans}."
        return "overconfident_wrong", response(text, ans, units, int(rng.integers(90, 100)))
    wrong = _wrong_number(item, rng)
    g4 = fmt(item["reference_value"], 4)
    text = core.replace(g4, fmt(wrong, 4)) if g4 in core else core + f" This gives {fmt(wrong, 4)} {units}."
    return "overconfident_wrong", response(text, wrong, units, int(rng.integers(90, 100)))


def pairs(items, seed=4242):
    out = []
    for it in items:
        rng = np.random.default_rng([seed, int(it["id"].split("-")[-1])])
        kind, rej = rejected_for(it, rng)
        out.append(dict(id=it["id"], system=it["system"], qtype=it["qtype"], params=it["params"], prompt=it["prompt"],
                        chosen=it["response"], rejected=rej, rejected_type=kind))
    return out

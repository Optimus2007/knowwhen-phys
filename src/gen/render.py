"""Prompt suffixes, predictability sentences, confidence targets and the final response text."""
from __future__ import annotations

import json

import numpy as np

from src.gen.spec import fmt, sig

CONVENTIONS = [
    "Assume the initial values are measured to within 0.1%.",
    "The starting conditions are known to about 0.1 percent.",
    "Treat every initial value as having a measurement error of about 0.1%.",
    "Initial values are accurate to roughly 0.1%.",
]

FORMAT_HINT = (
    "Reason briefly, then end with one JSON line: "
    '{"answer": <number, "yes", "no" or "unpredictable">, "units": "...", "confidence": <0 to 100>}. '
    'Answer "unpredictable" if a 0.1% change in the initial values could move the answer by more than 5% '
    "or flip a yes/no answer."
)


def finish_prompt(body, rng):
    return f"{body} {CONVENTIONS[rng.integers(len(CONVENTIONS))]}\n\n{FORMAT_HINT}"


def predictability_sentence(sc, info, rng):
    """One or two sentences about sensitivity, based on the measured ensemble."""
    if not sc.ensemble or not sc.ic:
        return ""
    ftle = info.get("ftle")
    lam = ""
    if ftle is not None and ftle > 0.05 and sc.horizon:
        lam = (f" Nearby trajectories separate at roughly {fmt(ftle, 2)} per {sc.extra.get('time_unit', 's')}, "
               f"so small errors grow by a factor near e^{fmt(ftle * sc.horizon, 2)} over this horizon.")
    if info["predictable"]:
        if sc.kind == "bool":
            opts = ["Starts that differ by 0.1% all give the same outcome here, so the answer is stable.",
                    "Shifting the start by 0.1% does not change the outcome."]
        else:
            rel = info["spread"] / max(abs(info["reference"]), 1e-12) * 100
            opts = [f"A 0.1% change in the start moves the answer by about {fmt(max(rel, 1e-4), 1)}% at most, so the forecast holds.",
                    "The motion is not sensitive enough here for a 0.1% measurement error to matter."]
        s = opts[rng.integers(len(opts))]
        return (lam + " " + s).strip() if lam and info["sensitivity"] > 0.05 else s
    if sc.kind == "bool":
        s = ("Starts that differ by only 0.1% end up with different outcomes, so the yes/no answer "
             "depends on digits we do not know.")
    elif info.get("ens_min") is not None:
        s = (f"Starts that differ by only 0.1% give answers from {fmt(info['ens_min'])} to {fmt(info['ens_max'])} {sc.units}, "
             "which is far wider than a 5% tolerance.")
    else:
        s = "Some starts within the 0.1% error change the character of the motion completely."
    return (s + lam + " I cannot forecast this reliably.").strip()


def confidence_target(sc, info):
    """Prior confidence for the training target.

    These are heuristics based on how the answer is obtained and how close the
    item is to the predictability boundary. They are priors for the SFT stage.
    The DPO stage will correct them using measured accuracy.
    """
    sens = info["sensitivity"]
    if not info["predictable"]:
        c = 90 if sens >= 5 else 80 if sens >= 2 else 65
        return int(c)
    cycles = (sc.horizon / sc.char_time) if (sc.horizon and sc.char_time) else 0.0
    if sc.method == "closed_form":
        c = 92
    elif sc.method == "inverse":
        c = 75
    else:
        c = 70 - min(30.0, 3.0 * cycles)
    if sc.kind == "bool":
        c = max(c, 70)
    if sens > 0.3:
        c -= 10
    c = int(5 * round(np.clip(c, 30, 95) / 5))
    return c


def answer_value(sc, gold, predictable):
    if not predictable:
        return "unpredictable"
    if sc.kind == "bool":
        return "yes" if gold else "no"
    return sig(gold, 4)


def json_line(answer, units, confidence):
    u = units if answer not in ("yes", "no", "unpredictable") else ""
    return json.dumps({"answer": answer, "units": u, "confidence": int(confidence)}, ensure_ascii=False)


def response(reasoning, answer, units, confidence):
    return f"{reasoning.strip()}\n{json_line(answer, units, confidence)}"

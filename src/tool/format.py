"""Prompt and completion format for tool mode. The eval harness and the training data share it.

A tool mode prompt is the normal benchmark prompt plus TOOL_HINT. The model writes a short plan,
one ```python block, and stops at the ```output fence. The harness runs the block with
src/tool/sandbox.py, appends the printed output and a closing fence, and lets the model finish
with its usual JSON line.
"""
from __future__ import annotations

import json

TOOL_HINT = (
    "\n\nYou can run Python once. Write one ```python block that defines answer(p), returning the answer for the "
    "parameter dict p, and ends with check(answer, P, ic=..., floor=..., periodic=...). numpy as np, math, "
    "solve_ivp, ellipk, RTOL, ATOL and wrap180 are already imported. check runs answer(P) and 8 starts with the "
    "initial values in ic moved by 0.1%, and prints RESULT with the answer and whether it is predictable. "
    "After the output, end with the JSON line."
)
OUTPUT_OPEN = "```output\n"

# The first line of every tool mode training row, one per system with a tested program.
PLAN = {
    "pendulum": "I write the pendulum's equation of motion (or its energy formula) as code and let check() test 0.1% changes in the start.",
    "driven_pendulum": "The driven pendulum has no closed form, so I integrate it in code and let check() test 0.1% changes in the start.",
    "spring": "The spring and damper equation has an exact solution, which I code up, and check() tests 0.1% changes in the start.",
    "projectile": "Quadratic drag has no closed form, so I integrate the flight in code until it lands and let check() test 0.1% changes.",
    "cartpole": "I integrate the CartPole equations in code and let check() test 0.1% changes in the start.",
    "orbit": "I use the orbital elements and Kepler's equation in code, and check() tests 0.1% changes in the start.",
    "rocket": "I integrate the burn and the coast in code, with drag and gravity falling off with height.",
}

# Plan line rule (2026-12-08): a tool answer whose first line is not a trained plan line was improvised
# for a system without a tested program. Its confidence is set to the hit rate of such answers on
# training data (run 6 on 1,500 sft_extra items: numbers and yes/no 43 of 254, "unpredictable" 8 of 23).
PLAN_CAP = {"answer": 15, "abstain": 35}


def improvised(transcript: str) -> bool:
    return transcript.strip().split("\n", 1)[0].strip() not in set(PLAN.values())


def plan_rule(transcript: str, final: str) -> str:
    """final with its JSON line's confidence set by the plan line rule (unchanged for a trained plan line)."""
    if not improvised(transcript):
        return final
    lines = final.strip().split("\n")
    try:
        obj = json.loads(lines[-1])
    except json.JSONDecodeError:
        return final
    obj["confidence"] = PLAN_CAP["abstain" if obj.get("answer") == "unpredictable" else "answer"]
    return "\n".join(lines[:-1] + [json.dumps(obj, ensure_ascii=False)])
STOP = "```output"


def _fmt_num(x):
    return float(f"{x:.4g}")


def finish(result: dict, kind: str, units: str):
    """Answer, confidence and closing sentence from a RESULT dict."""
    ans, pred = result.get("answer"), result.get("predictable")
    if ans is None:
        return "unpredictable", 60, "The program finds no valid answer for some starts, so I cannot give one reliably."
    if pred is False:
        if kind == "bool":
            strong = result.get("flips", 0) >= 2
            why = f"{result.get('flips')} of the 8 nudged starts give the other answer"
        else:
            sp, tol = result.get("spread"), result.get("tol")
            strong = sp is None or (tol and sp > 2 * tol)
            why = ("some nudged starts give no answer" if sp is None
                   else f"the nudged starts spread by up to {sp:.4g}, more than the tolerance {tol:.4g}")
        nom = ("yes" if ans else "no") if kind == "bool" else f"{ans:.4g}"
        return "unpredictable", 85 if strong else 60, f"The nominal start gives {nom}, but {why}, so the answer is unpredictable."
    if kind == "bool":
        a = "yes" if ans else "no"
        tail = " and all 8 nudged starts agree." if pred else "."
        return a, 85, f"The program gives {a}{tail}"
    a = _fmt_num(ans)
    if pred:
        sp, tol = result["spread"], result["tol"]
        conf = 85 if sp < 0.5 * tol else 70
        return a, conf, f"The answer is {a} {units}. The 8 nudged starts stay within {sp:.3g} of it (tolerance {tol:.3g}), so it is predictable."
    return a, 80, f"The answer is {a} {units}."


def completion(plan: str, code: str, stdout: str, result: dict, kind: str, units: str):
    ans, conf, sentence = finish(result, kind, units)
    u = units if ans not in ("yes", "no", "unpredictable") else ""
    line = json.dumps({"answer": ans, "units": u, "confidence": int(conf)}, ensure_ascii=False)
    return f"{plan}\n```python\n{code.strip()}\n```\n{OUTPUT_OPEN}{stdout.strip()}\n```\n{sentence}\n{line}"

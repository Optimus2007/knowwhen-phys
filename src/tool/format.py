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

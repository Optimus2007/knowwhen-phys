"""Parse model outputs and score them against KnowWhen-Phys-Bench gold.

Scoring rules (also in docs/BENCHMARK.md):
* gold "unpredictable": correct only if the model answers "unpredictable".
* gold yes/no: correct if the model gives the same word.
* gold number: correct if the model gives a number within the item tolerance
  (max(5% of gold, absolute floor)), measured on the circle for angles.
* The answer is read from the last JSON object with an "answer" key. If the
  JSON is invalid (small models often copy the hint literally, as in
  {"answer": 4.83, "yes", "no", ...}) the values after "answer": and
  "confidence": are read with a regex instead, and strict_json is False.
* An output with no readable answer is wrong, and its confidence is set
  to 50 so a broken output can neither help nor hurt calibration much. The
  format failure rate is reported on its own.
"""
from __future__ import annotations

import json
import math
import re

import numpy as np

UNPRED = "unpredictable"
DEFAULT_CONF = 50.0
_THINK = re.compile(r"<think>.*?</think>", re.S)
_ANS = re.compile(r'"answer"\s*:\s*("(?:[^"\\]|\\.)*"|[-+]?[\d.]+(?:[eE][-+]?\d+)?|true|false)')
_CONF = re.compile(r'"confidence"\s*:\s*"?([-+]?[\d.]+)')
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _json_candidates(text):
    """Yield every balanced {...} substring, last one first."""
    out, depth, start = [], 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                out.append(text[start:i + 1])
    return reversed(out)


def _to_number(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, str):
        m = _NUM.search(x.replace(",", ""))
        return float(m.group()) if m else None
    return None


def normalise_answer(a):
    """Return "yes", "no", "unpredictable", a float, or None."""
    if isinstance(a, str):
        s = a.strip().strip(".").lower()
        if "unpredict" in s:
            return UNPRED
        if s in ("yes", "true", "y"):
            return "yes"
        if s in ("no", "false", "n"):
            return "no"
        return _to_number(s)
    if isinstance(a, bool):
        return "yes" if a else "no"
    return _to_number(a)


def _finish(raw_ans, raw_conf, strict):
    ans = normalise_answer(raw_ans)
    conf = _to_number(raw_conf)
    conf_ok = conf is not None
    if conf is None:
        conf = DEFAULT_CONF
    elif 0 < conf <= 1 and isinstance(raw_conf, float):
        conf *= 100  # a probability given as a fraction
    conf = float(min(max(conf, 0.0), 100.0))
    return dict(answer=ans, confidence=conf, ok=ans is not None and conf_ok, strict_json=strict)


def parse(text: str):
    """Return dict(answer, confidence, ok, strict_json) from a raw model response."""
    text = _THINK.sub("", text or "")
    for cand in _json_candidates(text):
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "answer" in obj:
            return _finish(obj["answer"], obj.get("confidence"), True)
    hits = list(_ANS.finditer(text))
    if hits:
        last = hits[-1]
        g = last.group(1)
        if g[0] == '"' or g in ("true", "false"):
            try:
                raw = json.loads(g, strict=False)
            except json.JSONDecodeError:
                raw = g.strip('"')
        else:
            raw = g
        c = _CONF.search(text, last.end()) or (list(_CONF.finditer(text)) or [None])[-1]
        raw_c = c.group(1) if c else None
        if raw_c is not None and "." in raw_c:
            raw_c = float(raw_c)
        return _finish(raw, raw_c, False)
    return dict(answer=None, confidence=DEFAULT_CONF, ok=False, strict_json=False)


def gold_answer(item):
    return UNPRED if not item["predictable"] else item["gold"]["answer"]


def is_correct(item, answer):
    if answer is None:
        return False
    if not item["predictable"]:
        return answer == UNPRED
    if item["kind"] == "bool":
        return answer == item["gold"]["answer"]
    if not isinstance(answer, float):
        return False
    ref = item["reference_value"]
    if item.get("periodic"):
        err = float(np.abs((answer - ref + item["periodic"] / 2) % item["periodic"] - item["periodic"] / 2))
    else:
        err = abs(answer - ref)
    return err <= item["tol"] + 1e-12


def score_item(item, text):
    p = parse(text)
    return dict(
        id=item["id"], split=item["split"], system=item["system"], qtype=item["qtype"], kind=item["kind"],
        predictable=item["predictable"], answer=p["answer"], confidence=p["confidence"], format_ok=p["ok"], strict_json=p["strict_json"],
        abstained=p["answer"] == UNPRED, correct=is_correct(item, p["answer"]),
    )

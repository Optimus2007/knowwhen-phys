"""Check rows returned by Adaptive Data against the simulator gold.

    python scripts/validate_adapted.py data/adaption/adapted_slice5k.jsonl \
        --source data/generated/sft.jsonl --out data/adaption/adapted_slice5k.clean.jsonl

A row is kept only if:
* it can be matched to its source item (by id, or by its original prompt),
* the adapted prompt contains exactly the same scenario numbers as the source
  prompt (nothing dropped, added or converted),
* the adapted completion ends in one valid JSON line {answer, units, confidence} whose answer and confidence equal
  the source completion's,
* the adapted prompt does not leak a test item (scripts/check_leakage.py rules).
Kept rows are written as {id, prompt, completion}. With
--keep-original-completion the adapted prompt is paired with the source
completion, so only the prompt checks can fail. A summary of every reject
reason is printed and saved next to the output.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.score import parse  # noqa: E402
from src.gen.leakage import heldout_violation, load_test_items, near_duplicate_index, numbers  # noqa: E402

PROMPT_KEYS = ["enhanced_prompt", "adapted_prompt", "prompt", "instruction", "input"]
COMPLETION_KEYS = ["enhanced_completion", "adapted_completion", "completion", "response", "output", "chosen"]
ORIG_PROMPT_KEYS = ["original_prompt", "source_prompt", "prompt"]


def first(row, keys):
    for k in keys:
        if row.get(k):
            return k, row[k]
    return None, None


LIST_MARKER = re.compile(r"^\s*(?:#+\s*)?(?:step\s*)?\d+[.):]\s", re.I | re.M)


def scenario_numbers(prompt):
    """Numbers in a prompt, ignoring numbered list markers such as "3. " or "Step 2:"."""
    return numbers(LIST_MARKER.sub(" ", prompt))


def last_line_is_json(text):
    try:
        obj = json.loads(text.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return False
    return isinstance(obj, dict) and set(obj) == {"answer", "units", "confidence"}


def same_answer(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-9 + 1e-9 * abs(b)
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapted")
    ap.add_argument("--source", default=str(ROOT / "data/generated/sft.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-original-completion", action="store_true",
                    help="use the adapted prompt with the source completion (exact gold answer and confidence)")
    a = ap.parse_args()

    src = [json.loads(l) for l in open(a.source)]
    by_id = {r["id"]: r for r in src}
    by_prompt = {r["prompt"].strip(): r for r in src}
    idx = near_duplicate_index(load_test_items())
    rows = [json.loads(l) for l in open(a.adapted) if l.strip()]
    print("columns in adapted file:", sorted(rows[0]) if rows else None)

    reasons, kept, changed_prompt = Counter(), [], 0
    for row in rows:
        s = by_id.get(row.get("id"))
        if s is None:
            for k in ORIG_PROMPT_KEYS:
                if row.get(k) and row[k].strip() in by_prompt:
                    s = by_prompt[row[k].strip()]
                    break
        if s is None:
            reasons["unmatched"] += 1
            continue
        pk, prompt = first(row, PROMPT_KEYS)
        ck, comp = first(row, COMPLETION_KEYS)
        if not prompt or not comp:
            reasons["missing prompt or completion"] += 1
            continue
        if scenario_numbers(prompt) != scenario_numbers(s["prompt"]):
            reasons["prompt numbers changed"] += 1
            continue
        if a.keep_original_completion:
            comp = s["response"]
        p_new, p_old = parse(comp), parse(s["response"])
        if not p_new["strict_json"] or not last_line_is_json(comp):
            reasons["completion JSON invalid"] += 1
            continue
        if not same_answer(p_new["answer"], p_old["answer"]):
            reasons["answer changed"] += 1
            continue
        if p_new["confidence"] != p_old["confidence"]:
            reasons["confidence changed"] += 1
            continue
        probe = dict(system=s["system"], params=s["params"], prompt=prompt)
        if idx.find(probe) or heldout_violation(probe):
            reasons["leaks a test item"] += 1
            continue
        changed_prompt += prompt.strip() != s["prompt"].strip()
        kept.append(dict(id=s["id"], prompt=prompt, completion=comp))

    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in kept))
    summary = dict(rows_in=len(rows), kept=len(kept), prompts_rephrased=changed_prompt,
                   rejected=dict(reasons), prompt_column=pk, completion_column=ck)
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

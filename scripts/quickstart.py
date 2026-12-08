"""Ask KnowWhen-Phys a question. Needs a GPU with about 10 GB (bf16) and
transformers 5.x plus peft.

    python scripts/quickstart.py --adapter <hf repo or local folder> [--question "..."] [--tool]

The model was trained and measured with the precision line and the format
line below at the end of every question, with thinking off and greedy
decoding, so keep those.

--tool is the mode behind the headline numbers. The model writes one Python block, the block runs in
a restricted subprocess (src/tool/sandbox.py: only math, numpy, scipy, json and cmath, no files, a CPU
time limit), and the model finishes after reading the output. If the code fails or the answer has no
valid JSON line, the plain answer is used instead (the fallback rule in scripts/fallback_eval.py). If the
answer's first line is not one of the 7 plan sentences the model was trained with, it improvised the
program, and its confidence is set to 15 (35 for "unpredictable"), the plan line rule in src/tool/format.py.
Run it from the GitHub repo, since it needs src/tool and src/eval.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

BASE = "Qwen/Qwen3.5-4B"
SUFFIX = (" Treat every initial value as having a measurement error of about 0.1%.\n\n"
          'Reason briefly, then end with one JSON line: {"answer": <number, "yes", "no" or "unpredictable">, '
          '"units": "...", "confidence": <0 to 100>}. Answer "unpredictable" if a 0.1% change in the initial '
          "values could move the answer by more than 5% or flip a yes/no answer.")
EXAMPLE = ("A block of mass 1.19 kg slides without friction, held by a spring (k = 98.9 N/m) and a viscous damper "
           "(c = 12.6 N s/m). What is the period of its damped oscillation, in seconds?")


def load(adapter):
    tok = AutoTokenizer.from_pretrained(BASE)
    # the adapter was trained on the full Qwen3.5 checkpoint, whose text layers sit under model.language_model
    model = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload().eval()
    return model, tok


@torch.inference_mode()
def ask(model, tok, question, max_new_tokens=1024):
    msgs = [{"role": "user", "content": question.strip() + SUFFIX}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt",
                                  return_dict=True).to(model.device)
    out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
    text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    try:
        answer = json.loads(text.splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        answer = None
    return text, answer


def parse_last_json(text):
    try:
        return json.loads(text.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return None


@torch.inference_mode()
def ask_tool(model, tok, question):
    """Tool mode with the plain fallback. Returns (transcript, answer, used)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.eval.tool_loop import tool_generate
    from src.tool.format import TOOL_HINT, improvised, plan_rule

    prompt = question.strip() + SUFFIX + TOOL_HINT

    def gen(pairs, max_new, stop):
        outs = []
        for p, so_far in pairs:
            ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                          enable_thinking=False, return_tensors="pt", return_dict=True)
            full = torch.cat([ids["input_ids"], tok(so_far, add_special_tokens=False, return_tensors="pt")["input_ids"]], 1)
            full = full.to(model.device)
            kw = dict(stop_strings=[stop], tokenizer=tok) if stop else {}
            o = model.generate(input_ids=full, attention_mask=torch.ones_like(full), max_new_tokens=max_new,
                               do_sample=False, **kw)
            outs.append(tok.decode(o[0, full.shape[1]:], skip_special_tokens=True))
        return outs

    r = tool_generate(gen, [prompt])[0]
    answer = parse_last_json(r["final"])
    if r["ran"] and r["run_ok"] and answer is not None:
        if improvised(r["transcript"]):  # no tested program for this system: plan line rule
            answer = parse_last_json(plan_rule(r["transcript"], r["final"]))
            return r["transcript"] + "\n\n[improvised program, confidence set by the plan line rule]", answer, "tool"
        return r["transcript"], answer, "tool"
    text, answer = ask(model, tok, question)
    return r["transcript"] + "\n\n[code failed or no JSON line, plain answer used]\n" + text, answer, "plain"


def recalibrate(answer, recal_path):
    """Apply a Platt map fitted on the validation split. Run 5 shipped one (tag sft-r5 of the model repo);
    run 6 does not."""
    m = json.load(open(recal_path))["map"]
    a, b = m["abstain"] if answer.get("answer") == "unpredictable" else m["answer"]
    p = min(max(float(answer["confidence"]) / 100, 0.01), 0.99)
    return dict(answer, confidence=round(100 / (1 + math.exp(-(a * math.log(p / (1 - p)) + b)))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--question", default=EXAMPLE)
    ap.add_argument("--recal", default=None, help="a recalibration.json (optional, run 5 only)")
    ap.add_argument("--tool", action="store_true", help="let the model run one Python block (see above)")
    a = ap.parse_args()
    model, tok = load(a.adapter)
    if a.tool:
        text, answer, used = ask_tool(model, tok, a.question)
        print(text)
        print("parsed:", answer, f"({used} answer)")
    else:
        text, answer = ask(model, tok, a.question)
        print(text)
        print("parsed:", answer)
    if a.recal and answer:
        print("recalibrated:", recalibrate(answer, a.recal))

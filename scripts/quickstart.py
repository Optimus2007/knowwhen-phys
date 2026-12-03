"""Ask KnowWhen-Phys a question. Needs a GPU with about 10 GB (bf16) and
transformers 5.x plus peft.

    python scripts/quickstart.py --adapter <hf repo or local folder> [--question "..."]

The model was trained and measured with the precision line and the format
line below at the end of every question, with thinking off and greedy
decoding, so keep those.
"""
import argparse
import json
import math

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


def recalibrate(answer, recal_path):
    """Apply the Platt map fitted on the validation split (recalibration.json in the model repo)."""
    m = json.load(open(recal_path))["map"]
    a, b = m["abstain"] if answer.get("answer") == "unpredictable" else m["answer"]
    p = min(max(float(answer["confidence"]) / 100, 0.01), 0.99)
    return dict(answer, confidence=round(100 / (1 + math.exp(-(a * math.log(p / (1 - p)) + b)))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--question", default=EXAMPLE)
    ap.add_argument("--recal", default=None, help="recalibration.json from the model repo (optional)")
    a = ap.parse_args()
    model, tok = load(a.adapter)
    text, answer = ask(model, tok, a.question)
    print(text)
    print("parsed:", answer)
    if a.recal and answer:
        print("recalibrated:", recalibrate(answer, a.recal))

"""Run a model on KnowWhen-Phys-Bench locally with MLX (Apple silicon).

    python -m src.eval.run_mlx --model mlx-community/Qwen3.5-4B-4bit --mode zero \
        --splits test_id test_ood_params test_ood_systems [--n 300] [--adapter path]

Greedy decoding, thinking off. Outputs go to outputs/preds/<tag>/<split>.jsonl
and the run resumes from whatever is already there.

Budget forcing: if an output hits --max-tokens without finishing, the text
FORCE_SUFFIX is appended and the model writes up to 48 more tokens, so every
item ends with an answer. Those items are marked forced=True.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))

from src.eval.prompts import few_shot_examples, messages  # noqa: E402

FORCE_SUFFIX = '\n\nI have to stop here. My final answer:\n{"answer":'
SPLITS = ["test_id", "test_ood_params", "test_ood_systems"]


LOCAL_SPLITS = {"val": "data/generated/val.jsonl", "val_ood_systems": "data/generated/val_ood_systems.jsonl", "sft_pool": "data/generated/sft_pool.jsonl",
               "sft_extra": "data/generated/sft_extra.jsonl"}


def split_path(split):
    """A bench test split, or a non test split from data/generated (val, or sft_pool for the sampling pass)."""
    return ROOT / LOCAL_SPLITS[split] if split in LOCAL_SPLITS else ROOT / "bench" / f"{split}.jsonl"


def load_split(split, n=None):
    """A bench test split, or "val" (data/generated/val.jsonl, never used for training)."""
    path = split_path(split)
    rows = [json.loads(l) for l in open(path)]
    return rows[:n] if n else rows


def tag_for(model, mode, adapter=None):
    name = model.split("/")[-1]
    return f"{name}{'+' + Path(adapter).name if adapter else ''}__{mode}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["zero", "few", "prompt"], default="zero")
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--n", type=int, default=None, help="first n items per split (items are stratified by system)")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    from mlx_lm import batch_generate, load

    model, tok = load(a.model, adapter_path=a.adapter)
    tag = a.tag or tag_for(a.model, a.mode, a.adapter)
    out_dir = ROOT / "outputs/preds" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    shots = few_shot_examples() if a.mode == "few" else None
    meta = dict(model=a.model, adapter=a.adapter, mode=a.mode, max_tokens=a.max_tokens, decoding="greedy",
                thinking=False, shots=[s["id"] for s in shots] if shots else None)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    for split in a.splits:
        path = out_dir / f"{split}.jsonl"
        done = set()
        if path.exists():
            done = {json.loads(l)["id"] for l in open(path) if l.strip()}
        todo = [it for it in load_split(split, a.n) if it["id"] not in done]
        enc = []
        for it in todo:
            ids = tok.apply_chat_template(messages(it, a.mode, shots), add_generation_prompt=True,
                                          enable_thinking=False, tokenize=True)
            enc.append((it, ids))
        enc.sort(key=lambda x: len(x[1]))
        t0, n_tok = time.time(), 0
        with open(path, "a") as f:
            for b in range(0, len(enc), a.batch):
                chunk = enc[b:b + a.batch]
                tb = time.time()
                res = batch_generate(model, tok, [ids for _, ids in chunk], max_tokens=a.max_tokens,
                                     return_token_ids=True)
                dt = time.time() - tb
                texts, outs = list(res.texts), list(res.token_ids)
                cut = [i for i, o in enumerate(outs) if len(o) >= a.max_tokens]
                if cut:
                    suf = tok.encode(FORCE_SUFFIX, add_special_tokens=False)
                    res2 = batch_generate(model, tok, [chunk[i][1] + outs[i] + suf for i in cut], max_tokens=48)
                    for i, t2 in zip(cut, res2.texts):
                        texts[i] = texts[i] + FORCE_SUFFIX + t2
                dt = time.time() - tb
                for j, ((it, ids), text, out_ids) in enumerate(zip(chunk, texts, outs)):
                    n_tok += len(out_ids)
                    f.write(json.dumps(dict(id=it["id"], output=text, prompt_tokens=len(ids),
                                            output_tokens=len(out_ids), truncated=j in cut, forced=j in cut,
                                            batch_seconds=round(dt, 2))) + "\n")
                f.flush()
                el = time.time() - t0
                print(f"[{tag}] {split} {min(b + a.batch, len(enc))}/{len(enc)} "
                      f"{n_tok / el:.0f} tok/s, {el / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

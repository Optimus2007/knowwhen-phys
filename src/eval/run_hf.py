"""Run a model on KnowWhen-Phys-Bench with Hugging Face transformers on a GPU
(used on Kaggle). Same prompts, greedy decoding, thinking off and budget
forcing as src/eval/run_mlx.py.

    python -m src.eval.run_hf --model Qwen/Qwen3.5-4B --mode zero --n 300 \
        [--shard 0 --num-shards 2] [--out outputs/preds]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.eval.prompts import few_shot_examples, messages
from src.eval.tool_loop import tool_generate
from src.tool.format import TOOL_HINT
from src.eval.run_mlx import FORCE_SUFFIX, SPLITS, load_split, tag_for

FORCE_TOKENS = 48


def load_model(name, dtype, device_map="cuda", adapter=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        if adapter:  # Adaption adapters use the multimodal layout (model.language_model.layers...)
            raise ValueError("load the multimodal class for adapters")
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map=device_map)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype, device_map=device_map)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        bs = [p for n, p in model.named_parameters() if "lora_B" in n]
        zero = sum(int(torch.count_nonzero(p) == 0) for p in bs)
        print(f"adapter: {len(bs)} lora_B tensors, {zero} all zero", flush=True)
        if not bs or zero:
            raise RuntimeError("adapter weights did not load (lora_B still zero)")
        model = model.merge_and_unload()  # same speed as the base model
        print("loaded adapter", adapter, flush=True)
    model.eval()
    return model, tok


@torch.inference_mode()
def generate(model, tok, id_lists, max_new, temperature=0.0, stop=None):
    pad = tok.pad_token_id
    L = max(len(x) for x in id_lists)
    ids = torch.full((len(id_lists), L), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, x in enumerate(id_lists):
        ids[i, L - len(x):] = torch.tensor(x)
        mask[i, L - len(x):] = 1
    out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), max_new_tokens=max_new,
                         do_sample=temperature > 0, temperature=temperature or None, top_p=0.95 if temperature > 0 else None,
                         top_k=None, pad_token_id=pad,
                         **(dict(stop_strings=[stop], tokenizer=tok) if stop else {}))
    res = []
    eos = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    eos |= {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>") if t in tok.get_vocab()}
    for row in out[:, L:].tolist():
        toks = []
        for t in row:
            if t in eos:
                break
            toks.append(t)
        res.append(toks)
    return res


def generate_safe(model, tok, id_lists, max_new, temperature=0.0, stop=None):
    """generate(), but on CUDA out of memory retry the batch as two halves."""
    try:
        return generate(model, tok, id_lists, max_new, temperature, stop)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(id_lists) == 1:
            raise
        h = len(id_lists) // 2
        print(f"OOM at batch {len(id_lists)}, splitting", flush=True)
        return (generate_safe(model, tok, id_lists[:h], max_new, temperature, stop)
                + generate_safe(model, tok, id_lists[h:], max_new, temperature, stop))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["zero", "few", "prompt"], default="zero")
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", default="outputs/preds")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter directory")
    ap.add_argument("--device-map", default="cuda", help='"auto" splits one model over all GPUs')
    ap.add_argument("--samples", type=int, default=1, help="answers per item; above 1 samples instead of greedy")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--tool", action="store_true", help="tool mode: the model may run one Python block (src/eval/tool_loop.py)")
    a = ap.parse_args()

    model, tok = load_model(a.model, getattr(torch, a.dtype), a.device_map, a.adapter)
    tag = a.tag or (tag_for(a.model, a.mode, a.adapter) + ("__tool" if a.tool else ""))
    out_dir = Path(a.out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    shots = few_shot_examples() if a.mode == "few" else None
    temp = a.temperature if a.samples > 1 else 0.0
    meta = dict(model=a.model, adapter=a.adapter, mode=a.mode, max_tokens=a.max_tokens, thinking=False,
                decoding=f"sampled, temperature {temp}, top_p 0.95, {a.samples} per item" if temp else "greedy",
                backend="transformers", dtype=a.dtype, shots=[s["id"] for s in shots] if shots else None, tool=a.tool)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    suf = tok.encode(FORCE_SUFFIX, add_special_tokens=False)

    for split in a.splits:
        path = out_dir / f"{split}.shard{a.shard}.jsonl"
        done = {(json.loads(l)["id"], json.loads(l).get("sample", 0)) for l in open(path)} if path.exists() else set()
        items = load_split(split, a.n)[a.shard::a.num_shards]
        enc = []
        for it in items:
            q = dict(it, prompt=it["prompt"] + TOOL_HINT) if a.tool else it
            ids = tok.apply_chat_template(messages(q, a.mode, shots), add_generation_prompt=True,
                                          enable_thinking=False, tokenize=True)
            if isinstance(ids, dict) or hasattr(ids, "input_ids"):
                ids = ids["input_ids"]
            for k in range(a.samples):
                if (it["id"], k) not in done:
                    enc.append((dict(it, _sample=k), list(ids)))
        enc.sort(key=lambda x: len(x[1]))
        t0, n_tok = time.time(), 0
        with open(path, "a") as f:
            for b in range(0, len(enc), a.batch):
                chunk = enc[b:b + a.batch]
                tb = time.time()
                if a.tool:
                    def gen(pairs, max_new, stop):
                        lists = [ids + tok.encode(txt, add_special_tokens=False) for ids, txt in pairs]
                        return [tok.decode(o, skip_special_tokens=True)
                                for o in generate_safe(model, tok, lists, max_new, temp, stop)]
                    res = tool_generate(gen, [ids for _, ids in chunk], a.max_tokens)
                    dt = time.time() - tb
                    for (it, ids), r in zip(chunk, res):
                        f.write(json.dumps(dict(id=it["id"], sample=it["_sample"], output=r["final"], transcript=r["transcript"],
                                                ran=r["ran"], run_ok=r["run_ok"], prompt_tokens=len(ids),
                                                batch_seconds=round(dt, 2))) + "\n")
                    f.flush()
                    print(f"[{tag} shard {a.shard}] {split} {min(b + a.batch, len(enc))}/{len(enc)} "
                          f"{(time.time() - t0) / 60:.1f} min", flush=True)
                    continue
                outs = generate_safe(model, tok, [ids for _, ids in chunk], a.max_tokens, temp)
                texts = [tok.decode(o, skip_special_tokens=True) for o in outs]
                cut = [i for i, o in enumerate(outs) if len(o) >= a.max_tokens]
                if cut:
                    extra = generate_safe(model, tok, [chunk[i][1] + outs[i] + suf for i in cut], FORCE_TOKENS, temp)
                    for i, e in zip(cut, extra):
                        texts[i] += FORCE_SUFFIX + tok.decode(e, skip_special_tokens=True)
                dt = time.time() - tb
                for j, ((it, ids), text, o) in enumerate(zip(chunk, texts, outs)):
                    n_tok += len(o)
                    f.write(json.dumps(dict(id=it["id"], sample=it["_sample"], output=text, prompt_tokens=len(ids), output_tokens=len(o),
                                            truncated=j in cut, forced=j in cut, batch_seconds=round(dt, 2))) + "\n")
                f.flush()
                el = time.time() - t0
                print(f"[{tag} shard {a.shard}] {split} {min(b + a.batch, len(enc))}/{len(enc)} "
                      f"{n_tok / el:.0f} tok/s, {el / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

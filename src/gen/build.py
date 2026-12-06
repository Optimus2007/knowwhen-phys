"""Build every split.

    python -m src.gen.build --splits test        # the three frozen test splits + manifest
    python -m src.gen.build --splits train       # val, sft and dpo (after the test splits exist)

Items are stratified: item i uses system i mod n_systems and cycles through
that system's question types, so every split is balanced by construction.
Each item has its own seed derived from (split seed, index), so any single
item can be regenerated on its own.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.gen import q_extra, q_heldout, q_train  # noqa: F401  (registers questions)
from src.gen.q_extra import EXTRA_SYSTEMS
from src.gen.render import answer_value, confidence_target, predictability_sentence, response
from src.gen import spec
from src.gen.spec import GENERATOR_VERSION, HELDOUT_SYSTEMS, QUESTIONS, TRAIN_SYSTEMS, evaluate, tolerance

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "bench"
DATA = ROOT / "data" / "generated"

SPLITS = {
    "test_id":          dict(seed=1001, systems=TRAIN_SYSTEMS, ood=False, n=1000, out=BENCH),
    "test_ood_params":  dict(seed=1002, systems=TRAIN_SYSTEMS, ood=True, n=1000, out=BENCH),
    "test_ood_systems": dict(seed=1003, systems=HELDOUT_SYSTEMS, ood=False, n=1000, out=BENCH),
    "val":              dict(seed=2001, systems=TRAIN_SYSTEMS, ood=False, n=1000, out=DATA),
    "sft":              dict(seed=3001, systems=TRAIN_SYSTEMS, ood=False, n=20000, out=DATA),
    "dpo":              dict(seed=4001, systems=TRAIN_SYSTEMS, ood=False, n=13000, out=DATA),
    # extra chaotic training systems (src/gen/q_extra.py), about 40% unpredictable after rebalancing
    "sft_extra":        dict(seed=5001, systems=EXTRA_SYSTEMS, ood=False, n=3000, out=DATA, unp=0.4),
    # prompts for abstention preference pairs: training and extra systems, as many unpredictable items as the pool gives
    "dpo_abstain":      dict(seed=6001, systems=TRAIN_SYSTEMS + EXTRA_SYSTEMS, ood=False, n=6000, out=DATA, unp=0.5),
    # dev set for the held out systems: never trained on, natural label mix like the test splits,
    # used to choose inference rules (for example the tool mode fallback) without looking at test
    "val_ood_systems":  dict(seed=7001, systems=HELDOUT_SYSTEMS, ood=False, n=300, out=DATA),
}
TEST_SPLITS = ["test_id", "test_ood_params", "test_ood_systems"]
TRAIN_SPLITS = ["val", "sft", "dpo", "sft_extra", "dpo_abstain"]
DEV_SPLITS = ["val_ood_systems"]  # checked against test for near duplicates, but not rebalanced


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def make_item(split, idx):
    cfg = SPLITS[split]
    systems = cfg["systems"]
    system = systems[idx % len(systems)]
    qtypes = sorted(QUESTIONS[system])
    qtype = qtypes[(idx // len(systems)) % len(qtypes)]
    ss = np.random.SeedSequence([cfg["seed"], idx])
    gen_seq, ens_seq, txt_seq = ss.spawn(3)
    rng = np.random.default_rng(gen_seq)
    ens_rng = np.random.default_rng(ens_seq)
    txt_rng = np.random.default_rng(txt_seq)
    errors = []
    for attempt in range(40):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                spec.OOD_LOG.clear()
                sc = QUESTIONS[system][qtype](rng, cfg["ood"])
                if sc is None:
                    continue
                ood_keys = sorted(set(spec.OOD_LOG))
                if cfg["ood"] and not ood_keys:
                    continue
                info = evaluate(sc, ens_rng)
                if info is None:
                    continue
                gold = info["reference"]
                if sc.kind == "num" and not np.isfinite(gold):
                    continue
                prompt = sc.prompt(spec.display(sc.params), txt_rng)
                core = sc.explain(sc.params, gold, info)
                ps = predictability_sentence(sc, info, txt_rng)
                reasoning = core + (" " + ps if ps else "")
        except (RuntimeError, ValueError, ZeroDivisionError, OverflowError, FloatingPointError) as e:
            errors.append(f"{type(e).__name__}: {e}")
            continue
        conf = confidence_target(sc, info)
        ans = answer_value(sc, gold, info["predictable"])
        item = dict(
            id=f"{split}-{idx:05d}", split=split, system=system, qtype=qtype, params=sc.params,
            ood_keys=ood_keys, prompt=prompt,
            gold=dict(answer=ans, units=sc.units if ans not in ("yes", "no", "unpredictable") else ""),
            reference_value=gold, kind=sc.kind, units=sc.units,
            tol=(tolerance(sc, gold) if sc.kind == "num" else None), periodic=sc.periodic,
            predictable=info["predictable"], sensitivity=info["sensitivity"], ftle=info["ftle"],
            ens_min=info["ens_min"], ens_max=info["ens_max"], horizon=sc.horizon, char_time=sc.char_time,
            method=sc.method, confidence=conf, reasoning=reasoning, reasoning_core=core, predictability_note=ps, response=response(reasoning, ans, sc.units, conf),
            attempts=attempt + 1, generator_version=GENERATOR_VERSION,
        )
        return _clean(item)
    raise RuntimeError(f"{split} {idx} {system}/{qtype} failed: {errors[-3:]}")


def _worker(args):
    split, idx = args
    try:
        return make_item(split, idx)
    except Exception:
        return dict(id=f"{split}-{idx:05d}", error=traceback.format_exc())


def generate(split, n=None, workers=None, start=0):
    n = SPLITS[split]["n"] if n is None else n
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    jobs = [(split, i) for i in range(start, start + n)]
    out, errs = [], []
    t0 = time.time()
    with Pool(workers) as pool:
        for k, it in enumerate(pool.imap(_worker, jobs, chunksize=4)):
            (errs if "error" in it else out).append(it)
            if (k + 1) % 500 == 0:
                el = time.time() - t0
                print(f"  {split}: {k + 1}/{n} in {el:.0f}s", file=sys.stderr, flush=True)
    return out, errs


POOL_FACTOR = 2.5
TARGET_UNPREDICTABLE = 0.20


def rebalance(items, n, target=None):
    """Training splits only: raise the share of unpredictable items to about 20%.

    Natural sampling gives only about 5 to 10% unpredictable items, too few to
    learn abstention. Test splits are never rebalanced.
    """
    unp = [it for it in items if not it["predictable"]]
    pred = [it for it in items if it["predictable"]]
    k_u = min(len(unp), int(round((target or TARGET_UNPREDICTABLE) * n)))
    k_p = min(len(pred), n - k_u)
    chosen = unp[:k_u] + pred[:k_p]
    return sorted(chosen, key=lambda it: it["id"])


def write_jsonl(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it, sort_keys=True, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def summary(items):
    c = Counter((it["system"]) for it in items)
    unp = sum(1 for it in items if not it["predictable"])
    return dict(n=len(items), unpredictable=unp, by_system=dict(c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="test", help="test, train, or a comma list of split names")
    ap.add_argument("--n", type=int, default=None, help="override item count (for quick runs)")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    names = TEST_SPLITS if a.splits == "test" else TRAIN_SPLITS if a.splits == "train" else a.splits.split(",")
    if any(s in TRAIN_SPLITS + DEV_SPLITS for s in names):
        from src.gen.leakage import load_test_items, near_duplicate_index
        tests = load_test_items()
        nd = near_duplicate_index(tests)
    for s in names:
        n = a.n or SPLITS[s]["n"]
        pool = int(n * POOL_FACTOR) if s in TRAIN_SPLITS else int(n * 1.1) if s in DEV_SPLITS else n
        items, errs = generate(s, pool, a.workers)
        if errs:
            print(f"{s}: {len(errs)} items failed, first error:\n{errs[0]['error']}", file=sys.stderr)
        if s in TRAIN_SPLITS:
            before = len(items)
            items = [it for it in items if not nd.is_leak(it)]
            print(f"{s}: dropped {before - len(items)} near duplicates of test items", file=sys.stderr)
            items = rebalance(items, n, SPLITS[s].get("unp"))
        elif s in DEV_SPLITS:
            before = len(items)
            items = [it for it in items if not nd.is_leak(it)]
            print(f"{s}: dropped {before - len(items)} near duplicates of test items", file=sys.stderr)
            if len(items) < n:
                raise SystemExit(f"{s}: only {len(items)} of {n} items left")
            items = items[:n]
        elif len(items) < n:
            raise SystemExit(f"{s}: only {len(items)} of {n} items built")
        write_jsonl(SPLITS[s]["out"] / f"{s}.jsonl", items)
        if s == "dpo":
            from src.gen.dpo import pairs
            write_jsonl(SPLITS[s]["out"] / "dpo_pairs.jsonl", pairs(items))
        print(json.dumps({s: summary(items)}))
    if names == TEST_SPLITS:
        from src.gen.leakage import write_manifest
        write_manifest()


if __name__ == "__main__":
    main()

"""Audit how well "unpredictable" can be told apart inside a (system, question type) group.

    python scripts/audit_predictability.py            # writes docs/results/predictability_audit.md
    python scripts/audit_predictability.py --quick    # fewer extra nudges, for a smoke test

Uses only generator data: val for scoring, the sft, dpo and dpo_abstain splits for anything
fitted. No test item and no model output is read.

1. Label stability. Each val item in a mixed group is rebuilt from its seed and rerun with 32
   fresh starts nudged by 0.1%. q = share of starts that land outside tolerance. The chance
   that a fresh 8 start ensemble gives the other label is then 1 - (1 - q)^8 for items labelled
   predictable and (1 - q)^8 for items labelled unpredictable.
2. Regime variables a person can compute from the prompt (energy against the top, drive
   strength, periapsis altitude, number of periods) and their within group AUROC.
3. The lambda T rule. A lambda table per (system, regime bin) is built from the stored ftle of
   the training splits, then val items are scored by table lambda times T against ln(50).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.gen import q_extra, q_heldout, q_train  # noqa: E402,F401  (registers questions)
from src.gen import spec  # noqa: E402
from src.gen.build import SPLITS  # noqa: E402
from src.gen.spec import MEAS_REL, QUESTIONS, perturb, tolerance  # noqa: E402
from src.sims import systems as S  # noqa: E402
from src.sims.core import periodic_diff  # noqa: E402

GEN = ROOT / "data/generated"
LN_RATIO = math.log(0.05 / MEAS_REL)  # ln(tolerance / initial error) = ln 50


def load(name):
    return [json.loads(line) for line in open(GEN / f"{name}.jsonl")]


def group(it):
    return it["system"], it["qtype"]


def mixed_groups(items):
    g = collections.defaultdict(list)
    for it in items:
        g[group(it)].append(it)
    return {k: v for k, v in g.items() if 0 < sum(not x["predictable"] for x in v) < len(v)}


# 1. label stability

def rebuild(item):
    """Regenerate the scenario of a val item from its seed (the gen stream only)."""
    split, idx = item["split"], int(item["id"].split("-")[-1])
    cfg = SPLITS[split]
    gen_seq = np.random.SeedSequence([cfg["seed"], idx]).spawn(3)[0]
    rng = np.random.default_rng(gen_seq)
    sc = None
    for _ in range(item["attempts"]):
        spec.OOD_LOG.clear()
        sc = QUESTIONS[item["system"]][item["qtype"]](rng, cfg["ood"])
    return sc


def outside_share(args):
    item, n = args
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            sc = rebuild(item)
            if sc is None or sc.params != item["params"]:
                return item["id"], None, "rebuild mismatch"
            rng = np.random.default_rng([777, int(item["id"].split("-")[-1])])
            sets = [sc.params] + [perturb(sc.params, sc.ic, MEAS_REL, rng) for _ in range(n)]
            ans = sc.solve(sets).answers
        except Exception as e:  # noqa: BLE001
            return item["id"], None, f"{type(e).__name__}: {e}"
    gold, ens = ans[0], ans[1:]
    if gold is None:
        return item["id"], None, "no gold"
    if sc.kind == "bool":
        out = [a is None or bool(a) != bool(gold) for a in ens]
    else:
        tol = tolerance(sc, gold)
        out = []
        for a in ens:
            if a is None:
                out.append(True)
                continue
            d = abs(periodic_diff(np.array([a]), gold, sc.periodic)[0]) if sc.periodic else abs(a - gold)
            out.append(d > tol)
    return item["id"], float(np.mean(out)), None


# 2. regime variables, computed from the numbers a prompt states

def regime(it):
    p, s, T = it["params"], it["system"], it["horizon"] or 0.0
    if s == "pendulum":
        e = 0.5 * p["L"] * p["w0"] ** 2 + p["g"] * (1 - math.cos(math.radians(p["th0"])))
        return {"E/E_top": e / (2 * p["g"]), "periods": T / it["char_time"] if it["char_time"] else None}
    if s == "driven_pendulum":
        w0 = math.sqrt(p["g"] / p["L"])
        return {"drive": p["tau0"] / (p["m"] * p["g"] * p["L"]), "damping": p["gamma"] / w0,
                "Om/w0": p["Om"] / w0, "periods": T / it["char_time"] if it["char_time"] else None}
    if s == "orbit":
        if "v0" not in p:
            return {}
        el = S.orbit_elements(S.R_EARTH + p["h0"], p["v0"], math.radians(p["gam"]))
        r = {"periapsis_alt": el["rp"] - S.R_EARTH, "eps": el["eps"]}
        if el["eps"] < 0:
            # da/a = k dv/v with k = 2 v^2 a / GM, and dP/P = 1.5 da/a. A 0.1% speed error shifts the
            # period, and the timing error grows linearly with the number of orbits N.
            a = -S.MU_EARTH / (2 * el["eps"])
            r["k"] = 2 * p["v0"] ** 2 * a / S.MU_EARTH
            if it["horizon"] and it["char_time"]:
                r["periods"] = T / it["char_time"]
                r["N*k"] = r["periods"] * r["k"]
        return r
    return {"periods": T / it["char_time"] if it["char_time"] else None}


def regime_bin(it):
    r = regime(it)
    if it["system"] == "pendulum":
        return round(min(r["E/E_top"], 2.0) * 10) / 10
    if it["system"] == "driven_pendulum":
        return (round(min(r["drive"], 3.0) * 4) / 4, round(min(r["damping"], 1.0) * 4) / 4)
    if it["system"] == "orbit":
        return round(max(min(r["periapsis_alt"], 2000), -2000) / 250)
    return 0


def within_auc(groups, score):
    """Unpredictable weighted mean of per group AUROC. score(it) -> float or None."""
    num = den = 0.0
    rows = []
    for k, g in sorted(groups.items()):
        ys, xs = [], []
        for it in g:
            v = score(it)
            if v is None or not np.isfinite(v):
                continue
            ys.append(0 if it["predictable"] else 1)
            xs.append(v)
        if len(set(ys)) < 2:
            continue
        a = roc_auc_score(ys, xs)
        rows.append((k, a, sum(ys), len(ys)))
        num += a * sum(ys)
        den += sum(ys)
    return (num / den if den else float("nan")), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n = 8 if args.quick else 32

    val = load("val")
    groups = mixed_groups(val)
    mixed = [it for g in groups.values() for it in g]
    out = [f"# Predictability audit (val, generator data only)\n",
           f"Written by `scripts/audit_predictability.py`. {len(val)} val items, "
           f"{sum(not i['predictable'] for i in val)} unpredictable. {len(groups)} mixed (system, question type) groups "
           f"with {len(mixed)} items and {sum(not i['predictable'] for i in mixed)} unpredictable. "
           "No test item and no model output is used.\n"]

    # 1. stability
    with Pool() as pool:
        res = pool.map(outside_share, [(it, n) for it in mixed])
    q = {i: v for i, v, _ in res if v is not None}
    errs = collections.Counter(e for _, v, e in res if v is None)
    flip = {}
    for it in mixed:
        if it["id"] not in q:
            continue
        stay = (1 - q[it["id"]]) ** 8
        flip[it["id"]] = (1 - stay) if it["predictable"] else stay
    fv = np.array(list(flip.values()))
    out.append(f"## 1. Label stability ({n} fresh nudged starts per item)\n")
    out.append(f"Rebuilt {len(q)} of {len(mixed)} items" + (f" (not rebuilt: {dict(errs)})" if errs else "") + ".\n")
    out.append("| chance a fresh 8 start ensemble gives the other label | items |\n|---|---|")
    for lo, hi in [(0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)]:
        out.append(f"| {lo:.2f} to {min(hi, 1):.2f} | {int(((fv >= lo) & (fv < hi)).sum())} |")
    out.append(f"\nExpected share of flipped labels among mixed group items: {fv.mean():.3f}. "
               f"Among the unpredictable ones: {np.mean([flip[i['id']] for i in mixed if i['id'] in flip and not i['predictable']]):.3f}.\n")
    by_g = collections.defaultdict(list)
    for it in mixed:
        if it["id"] in flip:
            by_g[group(it)].append(flip[it["id"]])
    out.append("| group | items | mean flip chance | items with flip chance >= 0.2 |\n|---|---|---|---|")
    for k, v in sorted(by_g.items()):
        out.append(f"| {k[0]} / {k[1]} | {len(v)} | {np.mean(v):.3f} | {sum(x >= 0.2 for x in v)} |")
    # soft label as a ceiling: q itself as a score
    a_soft, _ = within_auc(groups, lambda it: q.get(it["id"]))
    out.append(f"\nCeiling check: q from fresh nudges, used as a score, gives within group AUROC {a_soft:.3f} "
               "(this is what running the ensemble in code could reach).\n")

    # 2. regime variables
    out.append("## 2. Regime variables computed from the prompt\n")
    out.append("Within group AUROC, weighted by unpredictable count. Higher means more unpredictable.\n")
    out.append("| variable | within group AUROC |\n|---|---|")
    feats = sorted({k for it in mixed for k, v in regime(it).items() if v is not None})
    for f in feats:
        a, _ = within_auc(groups, lambda it, f=f: regime(it).get(f))
        b, _ = within_auc(groups, lambda it, f=f: None if regime(it).get(f) is None else -regime(it)[f])
        out.append(f"| {f} | {max(a, b):.3f} ({'higher' if a >= b else 'lower'} means unpredictable) |")
    a, _ = within_auc(groups, lambda it: it["horizon"])
    out.append(f"| horizon T | {a:.3f} |\n")

    # 3. lambda table from training splits, applied to val
    train = load("sft") + load("dpo") + load("dpo_abstain")
    tab = collections.defaultdict(list)
    for it in train:
        if it["ftle"] is not None and it["system"] in {"pendulum", "driven_pendulum", "orbit"}:
            tab[(it["system"], regime_bin(it))].append(it["ftle"])
    lam_sys = collections.defaultdict(list)
    for (s, _), v in tab.items():
        lam_sys[s] += v
    lam = {k: float(np.median(v)) for k, v in tab.items() if len(v) >= 20}

    def table_lam(it):
        return lam.get((it["system"], regime_bin(it)), float(np.median(lam_sys[it["system"]])) if lam_sys[it["system"]] else None)

    a_tab, rows = within_auc(groups, lambda it: (table_lam(it) or 0) * (it["horizon"] or 0))
    a_sim, _ = within_auc(groups, lambda it: (it["ftle"] or 0) * (it["horizon"] or 0))
    out.append("## 3. The lambda T rule\n")
    out.append(f"Lambda table: median stored ftle per (system, regime bin) over {len(train)} training split items, "
               f"{len(lam)} bins with at least 20 items. Rule: unpredictable when lambda T > ln 50 = {LN_RATIO:.2f}.\n")
    out.append(f"* Table lambda times T: within group AUROC {a_tab:.3f}.")
    out.append(f"* The item's own simulator ftle times T (not available to a model): {a_sim:.3f}.\n")
    out.append("| group | val unpredictable / items | AUROC of table lambda T |\n|---|---|---|")
    for k, a, u, m in rows:
        out.append(f"| {k[0]} / {k[1]} | {u} / {m} | {a:.3f} |")
    # the hard rule as a classifier
    tp = fp = pos = neg = 0
    for it in mixed:
        l = table_lam(it)
        if l is None or it["horizon"] is None:
            continue
        say = l * it["horizon"] > LN_RATIO
        if it["predictable"]:
            neg += 1
            fp += say
        else:
            pos += 1
            tp += say
    out.append(f"\nAs a hard rule inside mixed groups: recall {tp / pos:.2f}, false abstain {fp / neg:.2f} "
               f"({pos} unpredictable, {neg} predictable).\n")

    # 4. one computable chain per system, chosen from the physics before looking at val:
    # pendulum: energy against the top; orbit: N*k (or k when there is no horizon);
    # driven pendulum: table lambda times T. Other systems: horizon in periods.
    def chain(it):
        r = regime(it)
        if it["system"] == "pendulum":
            return r.get("E/E_top")
        if it["system"] == "orbit":
            return r.get("N*k", r.get("k"))
        if it["system"] == "driven_pendulum":
            lam_v = table_lam(it)
            return None if lam_v is None else lam_v * (it["horizon"] or 0)
        return r.get("periods")

    a_chain, rows = within_auc(groups, chain)
    out.append("## 4. One computable chain per system\n")
    out.append("Pendulum: energy against the top. Orbit: number of orbits times k = 2 v^2 a / GM, or k alone "
               "when the question has no time. Driven pendulum: table lambda times T. Chosen from the physics, not tuned on val.\n")
    out.append(f"Within group AUROC {a_chain:.3f}, against {a_soft:.3f} for the nudged ensemble run in code.\n")
    out.append("| group | val unpredictable / items | AUROC |\n|---|---|---|")
    for k, a, u, m in rows:
        out.append(f"| {k[0]} / {k[1]} | {u} / {m} | {a:.3f} |")

    path = ROOT / "docs/results/predictability_audit.md"
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

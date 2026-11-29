"""Benchmark metrics with bootstrap confidence intervals.

All metrics take the list of dicts returned by score.score_item.

acc          share of items answered correctly (abstaining is correct only on
             unpredictable items)
acc_pred     accuracy on predictable items
abst_recall  share of unpredictable items answered "unpredictable"
false_abst   share of predictable items answered "unpredictable"
abst_prec    share of "unpredictable" answers that were right
abst_f1      F1 of the "unpredictable" answer
bal_acc      mean of acc_pred and abst_recall, so the small unpredictable
             class counts as much as the rest
ece          expected calibration error, 10 equal width bins, confidence read
             as the probability that the answer is correct
brier        mean squared error of that probability
aurc         area under the risk/coverage curve when answers are kept in order
             of confidence (lower is better). Tied confidences form one group.
format_ok    share of outputs with a readable answer and confidence
strict_json  share of outputs whose final JSON line is valid JSON
"""
from __future__ import annotations

import numpy as np

METRICS = ["acc", "acc_pred", "abst_recall", "false_abst", "abst_prec", "abst_f1", "bal_acc",
           "ece", "brier", "aurc", "format_ok", "strict_json"]
LOWER_IS_BETTER = {"false_abst", "ece", "brier", "aurc"}


def arrays(rows):
    return dict(
        correct=np.array([r["correct"] for r in rows], float),
        conf=np.array([r["confidence"] for r in rows], float) / 100.0,
        pred=np.array([r["predictable"] for r in rows], bool),
        abst=np.array([r["abstained"] for r in rows], bool),
        fmt=np.array([r["format_ok"] for r in rows], float),
        strict=np.array([r.get("strict_json", False) for r in rows], float),
    )


def _div(a, b):
    return a / b if b else np.nan


def ece(conf, correct, bins=10):
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(conf[m].mean() - correct[m].mean())
    return total / len(conf)


def aurc(conf, correct):
    order = np.argsort(-conf, kind="stable")
    c, err = conf[order], 1.0 - correct[order]
    cum_err, n = np.cumsum(err), np.arange(1, len(c) + 1)
    # last index of each tie group
    last = np.r_[np.nonzero(np.diff(c))[0], len(c) - 1]
    sizes = np.diff(np.r_[-1, last])
    risk_at_group = cum_err[last] / n[last]
    return float(np.sum(risk_at_group * sizes) / len(c))


def compute(a):
    pred, abst, correct, conf = a["pred"], a["abst"], a["correct"], a["conf"]
    unp = ~pred
    acc_pred = _div(correct[pred].sum(), pred.sum())
    recall = _div((abst & unp).sum(), unp.sum())
    tp = (abst & unp).sum()
    prec = _div(tp, abst.sum())
    f1 = _div(2 * tp, abst.sum() + unp.sum()) if unp.sum() else np.nan
    return dict(
        acc=correct.mean(), acc_pred=acc_pred, abst_recall=recall,
        false_abst=_div((abst & pred).sum(), pred.sum()), abst_prec=prec, abst_f1=f1,
        bal_acc=np.nanmean([acc_pred, recall]) if unp.sum() else acc_pred,
        ece=ece(conf, correct), brier=float(np.mean((conf - correct) ** 2)), aurc=aurc(conf, correct),
        format_ok=a["fmt"].mean(), strict_json=a["strict"].mean(),
    )


def _take(a, idx):
    return {k: v[idx] for k, v in a.items()}


def bootstrap(rows, B=1000, seed=0, alpha=0.05):
    """Point estimate and percentile CI for every metric. Returns {metric: (pt, lo, hi)}."""
    a = arrays(rows)
    n = len(rows)
    pt = compute(a)
    rng = np.random.default_rng(seed)
    samples = {k: [] for k in METRICS}
    for _ in range(B):
        m = compute(_take(a, rng.integers(0, n, n)))
        for k in METRICS:
            samples[k].append(m[k])
    out = {}
    for k in METRICS:
        s = np.array(samples[k], float)
        s = s[~np.isnan(s)]
        lo, hi = (np.quantile(s, [alpha / 2, 1 - alpha / 2]) if len(s) else (np.nan, np.nan))
        out[k] = (float(pt[k]), float(lo), float(hi))
    return out


def paired_diff(rows_a, rows_b, metric, B=1000, seed=0):
    """Bootstrap CI of metric(b) minus metric(a) over the same items."""
    ia = {r["id"]: r for r in rows_a}
    common = [r["id"] for r in rows_b if r["id"] in ia]
    A = arrays([ia[i] for i in common])
    Bm = arrays([r for r in rows_b if r["id"] in ia])
    rng = np.random.default_rng(seed)
    n = len(common)
    d0 = compute(Bm)[metric] - compute(A)[metric]
    ds = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        ds.append(compute(_take(Bm, idx))[metric] - compute(_take(A, idx))[metric])
    ds = np.array(ds)
    ds = ds[~np.isnan(ds)]
    return float(d0), float(np.quantile(ds, 0.025)), float(np.quantile(ds, 0.975))

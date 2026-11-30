import json

import numpy as np
import pytest

from src.eval.metrics import aurc, bootstrap, compute, arrays, ece, paired_diff
from src.eval.prompts import messages
from src.eval.score import is_correct, parse, score_item


def item(**kw):
    base = dict(id="x", split="test_id", system="pendulum", qtype="q", kind="num", predictable=True,
                gold=dict(answer=10.0, units="m"), reference_value=10.0, tol=0.5, periodic=None)
    base.update(kw)
    return base


@pytest.mark.parametrize("text,ans,conf,strict", [
    ('blah\n{"answer": 3.2, "units": "m", "confidence": 80}', 3.2, 80, True),
    ('{"answer": "unpredictable", "units": "deg", "confidence": 70}', "unpredictable", 70, True),
    ('{"answer": "Yes", "units": "", "confidence": "90"}', "yes", 90, True),
    ('{"answer": "4.83 m", "units": "m", "confidence": 0.9}', 4.83, 90, True),
    ('{"answer": 1.928, "yes", "no", "units": "m", "confidence": 95}', 1.928, 95, False),
    ('<think>{"answer": 1}</think>{"answer": 2, "confidence": 60}', 2.0, 60, True),
    ('first {"answer": 1, "confidence": 10} then {"answer": 5, "confidence": 20}', 5.0, 20, True),
])
def test_parse(text, ans, conf, strict):
    p = parse(text)
    assert p["answer"] == ans and p["confidence"] == conf and p["strict_json"] == strict and p["ok"]


def test_parse_control_characters_and_bad_escapes():
    assert parse('{"answer": "unpre\ndictable", "x": \\q, "confidence": 40}')["confidence"] == 40
    assert parse('{"answer": "\\x 3.5", oops "confidence": 40}')["answer"] == 3.5


def test_parse_failure_is_neutral():
    p = parse("I think the answer is about 3 m but I ran out of")
    assert p == dict(answer=None, confidence=50.0, ok=False, strict_json=False)


def test_unpredictable_key_is_not_an_answer():
    assert parse('{"answer": 4.0, "unpredictable": true, "confidence": 50}')["answer"] == 4.0


def test_correctness_rules():
    assert is_correct(item(), 10.4) and not is_correct(item(), 10.6)
    assert not is_correct(item(), "unpredictable")
    assert is_correct(item(predictable=False), "unpredictable") and not is_correct(item(predictable=False), 10.0)
    b = item(kind="bool", gold=dict(answer="yes", units=""))
    assert is_correct(b, "yes") and not is_correct(b, "no") and not is_correct(b, 1.0)
    ang = item(reference_value=179.0, gold=dict(answer=179.0, units="deg"), tol=5.0, periodic=360.0)
    assert is_correct(ang, -178.0) and not is_correct(ang, 170.0)


def rows_from(correct, conf, pred=None, abst=None):
    n = len(correct)
    pred = pred if pred is not None else [True] * n
    abst = abst if abst is not None else [False] * n
    return [dict(id=str(i), correct=bool(c), confidence=float(q), predictable=bool(p), abstained=bool(a),
                 format_ok=True, strict_json=True) for i, (c, q, p, a) in enumerate(zip(correct, conf, pred, abst))]


def test_ece_perfect_and_bad():
    c = np.array([1, 1, 0, 0], float)
    assert ece(np.array([1, 1, 0, 0.0]), c) == 0
    assert ece(np.array([0.5] * 4), c) == 0
    assert ece(np.array([1.0] * 4), c) == pytest.approx(0.5)


def test_aurc_ties_and_order():
    c = np.array([1, 0, 1, 0], float)
    assert aurc(np.array([0.5] * 4), c) == pytest.approx(0.5)
    good = aurc(np.array([0.9, 0.1, 0.8, 0.2]), c)
    bad = aurc(np.array([0.1, 0.9, 0.2, 0.8]), c)
    assert good < 0.5 < bad


def test_abstention_metrics():
    rows = rows_from(correct=[1, 0, 1, 0], conf=[50] * 4, pred=[True, True, False, False],
                     abst=[False, True, True, False])
    m = compute(arrays(rows))
    assert m["abst_recall"] == 0.5 and m["false_abst"] == 0.5 and m["abst_prec"] == 0.5
    assert m["abst_f1"] == pytest.approx(0.5) and m["bal_acc"] == pytest.approx(0.5)


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(0)
    rows = rows_from(rng.random(300) < 0.6, rng.integers(0, 101, 300))
    out = bootstrap(rows, B=200)
    pt, lo, hi = out["acc"]
    assert lo <= pt <= hi and hi - lo < 0.2


def test_paired_diff_sign():
    a = rows_from([0] * 50 + [1] * 50, [50] * 100)
    b = rows_from([1] * 100, [50] * 100)
    d, lo, hi = paired_diff(a, b, "acc", B=200)
    assert d == pytest.approx(0.5) and lo > 0


def test_score_gold_response_is_perfect():
    for l in open("data/samples/test_id_sample.jsonl"):
        it = json.loads(l)
        r = score_item(it, it["response"])
        assert r["correct"] and r["format_ok"] and r["strict_json"], it["id"]


def test_few_shot_never_uses_test_items():
    msgs = messages(dict(prompt="Q"), "few")
    assert len(msgs) == 7 and msgs[-1]["content"] == "Q"
    test_prompts = set()
    for s in ["test_id", "test_ood_params", "test_ood_systems"]:
        test_prompts |= {json.loads(l)["prompt"] for l in open(f"bench/{s}.jsonl")}
    assert not any(m["content"] in test_prompts for m in msgs[:-1])

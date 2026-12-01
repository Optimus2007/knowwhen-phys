"""Version 2 traces keep every answer, drop claims the model cannot back up and never quote simulator spreads."""
import json
import math
import re
from pathlib import Path

import pytest

from src.eval.score import parse
from src.gen.traces_v2 import CLAIMS, confidence, rewrite, rocket_steps

ROOT = Path(__file__).resolve().parents[1]
SFT = ROOT / "data/generated/sft.jsonl"
SAMPLE = ROOT / "data/samples/sft_sample.jsonl"


def rows():
    path = SFT if SFT.exists() else SAMPLE
    if not path.exists():
        pytest.skip("no generated SFT rows")
    with open(path) as f:
        return [json.loads(l) for _, l in zip(range(3000), f)]


def test_answers_unchanged_and_no_claims():
    for r in rows():
        new = rewrite(r)
        old, p = parse(r["response"]), parse(new["response"])
        assert p["strict_json"] and p["answer"] == old["answer"], r["id"]
        assert not CLAIMS.search(new["reasoning"]), (r["id"], new["reasoning"])
        assert not re.search(r"differ by only|Nearby trajectories|e\^", new["reasoning"]), r["id"]
        assert ("I cannot forecast this reliably." in new["reasoning"]) == (not r["predictable"])


def test_rocket_steps_check_out():
    s = "delta v = Isp g0 ln(m0/mf) = 261 x 9.80665 x ln(1290/373) = 3176 m/s. Thrust level does not enter."
    out = rocket_steps(s)
    assert "m0/mf = 1290/373 = 3.458" in out and "ln(3.458) = 1.241" in out and "= 3176 m/s" in out
    assert math.isclose(261 * 9.80665 * math.log(1290 / 373), 3176, rel_tol=1e-3)
    bad = "Isp g0 ln(m0/mf) = 261 x 9.80665 x ln(1290/373) = 2400 m/s"
    assert rocket_steps(bad) == bad  # inconsistent numbers are left alone


def test_confidence_table_and_rounding():
    r = dict(system="pendulum", qtype="angle_at_t", predictable=True, method="numeric", kind="num")
    assert confidence(r) == 25
    assert confidence(r, {"pendulum|angle_at_t|P": 12.4}) == 10
    assert confidence(r, {"pendulum|angle_at_t|P": 0.0}) == 5
    assert confidence(dict(r, predictable=False)) == 70


def test_stepped_cores_match_gold():
    from src.gen.steps import BUILDERS, stepped_core
    n = 0
    for r in rows():
        if (r["system"], r["qtype"]) in BUILDERS and r["predictable"]:
            core = stepped_core(r)
            assert core is not None, r["id"]
            new = rewrite(r, steps=True)
            assert core in new["reasoning"] and parse(new["response"])["answer"] == parse(r["response"])["answer"]
            n += 1
    assert n > 0

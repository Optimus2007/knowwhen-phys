import json
import warnings

import numpy as np
import pytest

from src.gen import q_heldout, q_train  # noqa: F401
from src.gen.build import make_item
from src.gen.dpo import rejected_for
from src.gen.leakage import NearDuplicateIndex, heldout_violation, numbers
from src.gen.spec import HELDOUT_SYSTEMS, QUESTIONS, RANGES, TRAIN_SYSTEMS, Sampler

warnings.simplefilter("ignore", RuntimeWarning)


def last_json(text):
    return json.loads(text.strip().splitlines()[-1])


def test_registry_covers_all_systems():
    from src.gen.q_extra import EXTRA_SYSTEMS  # training only systems for the sft_extra split
    assert set(TRAIN_SYSTEMS) | set(HELDOUT_SYSTEMS) | set(EXTRA_SYSTEMS) == set(QUESTIONS)
    assert not set(TRAIN_SYSTEMS) & set(HELDOUT_SYSTEMS)


@pytest.mark.parametrize("split,idx", [("test_id", 0), ("test_id", 8), ("test_ood_params", 3), ("test_ood_systems", 2), ("sft", 11)])
def test_item_is_deterministic(split, idx):
    a, b = make_item(split, idx), make_item(split, idx)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


@pytest.mark.parametrize("idx", range(0, 49, 6))
def test_response_format(idx):
    it = make_item("sft", idx)
    j = last_json(it["response"])
    assert set(j) == {"answer", "units", "confidence"}
    assert 0 <= j["confidence"] <= 100
    if it["predictable"]:
        if it["kind"] == "bool":
            assert j["answer"] in ("yes", "no")
        else:
            assert isinstance(j["answer"], (int, float))
            assert abs(j["answer"] - it["reference_value"]) <= 1e-3 * abs(it["reference_value"]) + 1e-9
    else:
        assert j["answer"] == "unpredictable"
    assert "0.1%" in it["prompt"] or "0.1 percent" in it["prompt"]


def test_ood_items_have_out_of_range_params():
    for i in range(14):
        it = make_item("test_ood_params", i)
        assert it["ood_keys"], it["id"]


def test_sampler_in_range():
    rng = np.random.default_rng(0)
    sm = Sampler("pendulum", rng, False)
    sm.plan(["L"])
    for _ in range(200):
        v = sm("L")
        lo, hi = RANGES["pendulum"]["L"][:2]
        assert lo <= v <= hi


def test_chaotic_item_can_be_unpredictable():
    # the driven pendulum chaotic window must give some unpredictable labels
    labels = [make_item("sft", i)["predictable"] for i in range(1, 7 * 5 * 6, 7)]
    assert not all(labels)


def _fake_test():
    return dict(id="test_id-00001", system="pendulum", qtype="angle_at_t",
                params=dict(L=1.23, g=9.81, th0=45.6, w0=0.789, t=3.21),
                prompt="A pendulum of length 1.23 m, g = 9.81, starts at 45.6 degrees with 0.789 rad/s. Angle at t = 3.21 s?")


def test_leakage_exact_and_rephrased():
    idx = NearDuplicateIndex([_fake_test()])
    assert idx.find(dict(prompt=_fake_test()["prompt"]))[0] == "exact_prompt"
    rephr = "Rod length 1.23 m; released at 45.6 deg, spin 0.789 rad/s. Where is it after 3.21 s?"
    assert idx.find(dict(prompt=rephr))[0] == "all_test_numbers_present"
    near = dict(system="pendulum", params=dict(L=1.24, g=9.81, th0=45.9, w0=0.79, t=3.22), prompt="other text")
    assert idx.find(near)[0] == "near_duplicate_params"
    far = dict(system="pendulum", params=dict(L=2.0, g=9.81, th0=45.6, w0=0.789, t=3.21), prompt="other text 2.0")
    assert idx.find(far) is None


def test_heldout_detection():
    assert heldout_violation(dict(system="acrobot", prompt=""))
    assert heldout_violation(dict(prompt="A double pendulum has ..."))
    assert heldout_violation(dict(system="pendulum", prompt="A simple pendulum")) is None


def test_numbers_ignore_constants():
    assert numbers("g = 9.81 m/s^2 and L = 1.37 m") == {1.37}


def test_dpo_rejected_differs_from_chosen():
    for i in range(0, 40, 5):
        it = make_item("dpo", i)
        kind, rej = rejected_for(it, np.random.default_rng(i))
        assert rej != it["response"]
        rj, cj = last_json(rej), last_json(it["response"])
        assert rj["answer"] != cj["answer"]
        if not it["predictable"]:
            assert kind == "confident_guess"


def test_extra_systems_build_and_stay_out_of_test_splits():
    from src.gen.build import SPLITS, make_item
    from src.gen.q_extra import EXTRA_SYSTEMS
    from src.gen.spec import HELDOUT_SYSTEMS, TRAIN_SYSTEMS
    assert not set(EXTRA_SYSTEMS) & (set(TRAIN_SYSTEMS) | set(HELDOUT_SYSTEMS))
    assert all(set(SPLITS[s]["systems"]) <= set(TRAIN_SYSTEMS) | set(HELDOUT_SYSTEMS)
               for s in ("test_id", "test_ood_params", "test_ood_systems"))
    items = [make_item("sft_extra", i) for i in range(4)]
    assert {it["system"] for it in items} == set(EXTRA_SYSTEMS)
    assert all(it["prompt"] and it["response"] for it in items)

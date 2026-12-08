import json
import re
from pathlib import Path

from src.tool.programs import program
from src.tool.sandbox import run, static_check

ROOT = Path(__file__).resolve().parents[1]


def test_sandbox_blocks_imports_and_builtins():
    assert "ImportError" in static_check("import os")
    assert "ImportError" in static_check("from subprocess import run")
    assert "NameError" in static_check("open('x')")
    assert "AttributeError" in static_check("().__class__")
    assert static_check("import numpy as np\nfrom scipy.integrate import solve_ivp") is None


def test_sandbox_runs_and_times_out():
    r = run("print(np.sqrt(4.0))")
    assert r.ok and r.stdout.strip() == "2.0"
    r = run("while True:\n    pass", timeout=2)
    assert not r.ok and "Timeout" in r.error
    r = run("1 / 0")
    assert not r.ok and "ZeroDivisionError" in r.error


def test_gold_programs_match_generator_on_sample():
    items = [json.loads(line) for line in open(ROOT / "data/samples/val_sample.jsonl")]
    items = [it for it in items if it["system"] in
             {"pendulum", "spring", "projectile", "orbit", "rocket"} and it["predictable"]][:8]
    assert items
    for it in items:
        r = run(program(it), timeout=60)
        assert r.ok, (it["id"], r.error)
        res = json.loads(re.search(r"RESULT (\{.*\})", r.stdout).group(1))
        ref = it["reference_value"]
        if it["kind"] == "bool":
            assert bool(res["answer"]) == bool(ref), it["id"]
        else:
            d = abs(res["answer"] - ref)
            if it.get("periodic"):
                d = abs((d + it["periodic"] / 2) % it["periodic"] - it["periodic"] / 2)
            assert d <= 0.5 * it["tol"], (it["id"], res["answer"], ref)


def test_tool_completion_format_parses():
    from src.eval.score import parse
    from src.tool.format import completion
    res = {"answer": 12.3456, "spread": 0.1, "tol": 0.6, "predictable": True}
    text = completion("Plan.", "print(1)", 'RESULT {"answer": 12.3456}', res, "num", "m")
    p = parse(text)
    assert p["strict_json"] and p["answer"] == 12.35 and p["confidence"] == 85
    res = {"answer": -3.21, "spread": 35.4, "tol": 3.0, "predictable": False}
    text = completion("Plan.", "print(1)", "RESULT {}", res, "num", "deg")
    assert parse(text)["answer"] == "unpredictable" and "-3.21" in text


def test_v6_risk_bands():
    from src.gen.cues_v6 import confidence_v6, risk
    base = dict(system="pendulum", qtype="angle_at_t", horizon=10.0, char_time=2.0, predictable=True,
                params=dict(L=1.0, g=9.81, th0=10.0, w0=0.0))
    g, R, s, band, share = risk(base)
    assert g == "pend" and band == 0 and "below 20" in s
    near_top = dict(base, horizon=40.0, params=dict(L=1.0, g=9.81, th0=179.0, w0=0.0), predictable=False)
    g, R, s, band, share = risk(near_top)
    assert band == 2 and confidence_v6(near_top, 60, share) == 85
    assert risk(dict(base, system="spring")) is None


def test_tool_loop_with_fake_model_scores_gold():
    """The loop, sandbox and scorer together, with a fake model that writes the gold program."""
    from src.eval.score import score_item
    from src.eval.tool_loop import tool_generate
    from src.tool.format import STOP, finish

    items = [json.loads(line) for line in open(ROOT / "data/samples/val_sample.jsonl")]
    items = [it for it in items if it["system"] in {"pendulum", "orbit", "spring"}][:4]
    by_prompt = {it["prompt"]: it for it in items}

    def fake_gen(pairs, max_new, stop):
        out = []
        for prompt, so_far in pairs:
            it = by_prompt[prompt]
            if not so_far:
                out.append("Plan.\n```python\n" + program(it) + "```\n" + STOP)
            else:
                res = json.loads(re.search(r"RESULT (\{.*\})", so_far).group(1))
                ans, conf, sentence = finish(res, it["kind"], it["units"])
                u = it["units"] if ans not in ("yes", "no", "unpredictable") else ""
                out.append(sentence + "\n" + json.dumps({"answer": ans, "units": u, "confidence": conf}))
        return out

    res = tool_generate(fake_gen, [it["prompt"] for it in items])
    for it, r in zip(items, res):
        assert r["ran"] and r["run_ok"], r["transcript"][-300:]
        assert "RESULT" not in r["final"]
        assert score_item(it, r["final"])["correct"], (it["id"], r["final"])


def test_plan_rule_sets_confidence_only_for_improvised_programs():
    import json
    from src.tool.format import PLAN, PLAN_CAP, plan_rule
    final = 'The answer is 3.7.\n{"answer": 3.7, "units": "s", "confidence": 80}'
    known = PLAN["spring"] + "\n```python\ncheck(answer, P)\n```\n" + final
    assert plan_rule(known, final) == final
    new = "The two masses are coupled by springs.\n```python\ncheck(answer, P)\n```\n" + final
    assert json.loads(plan_rule(new, final).splitlines()[-1])["confidence"] == PLAN_CAP["answer"]
    unp = final.replace("3.7", '"unpredictable"')
    assert json.loads(plan_rule(new, unp).splitlines()[-1])["confidence"] == PLAN_CAP["abstain"]

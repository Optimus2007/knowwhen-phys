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

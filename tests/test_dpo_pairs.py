"""Preference pairs differ in the intended place only."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.eval.score import parse

ROOT = Path(__file__).resolve().parents[1]


def test_pairs(tmp_path):
    src = ROOT / "data/generated/sft_extra.jsonl"
    table = ROOT / "outputs/results/conf_table_sft_r4_val.json"
    if not (src.exists() and table.exists() and (ROOT / "data/generated/dpo.jsonl").exists()):
        pytest.skip("generated data not present")
    small = tmp_path / "abst.jsonl"
    small.write_text("".join(l for _, l in zip(range(300), open(src))))
    dpo = tmp_path / "dpo.jsonl"
    dpo.write_text("".join(l for _, l in zip(range(300), open(ROOT / "data/generated/dpo.jsonl"))))
    out = tmp_path / "pairs.jsonl"
    subprocess.run([sys.executable, "scripts/build_dpo.py", "--conf-table", str(table), "--abstain", str(small),
                    "--dpo", str(dpo), "--out", str(out)], cwd=ROOT, check=True, capture_output=True)
    rows = [json.loads(l) for l in open(out)]
    assert {r["kind"] for r in rows} == {"abstain", "commit", "conf"}
    for r in rows:
        c, j = parse(r["chosen"]), parse(r["rejected"])
        assert c["strict_json"] and j["strict_json"]
        if r["kind"] == "abstain":
            assert c["answer"] == "unpredictable" and j["answer"] != "unpredictable"
        elif r["kind"] == "commit":
            assert c["answer"] != "unpredictable" and j["answer"] == "unpredictable"
            assert "My estimate is" not in r["rejected"]
        else:
            assert r["chosen"].rsplit("\n", 1)[0] == r["rejected"].rsplit("\n", 1)[0]
            assert c["answer"] == j["answer"] and abs(c["confidence"] - j["confidence"]) >= 30

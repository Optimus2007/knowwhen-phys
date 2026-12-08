import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_v7_rows_keep_transcript_and_set_measured_confidence(tmp_path):
    items = [json.loads(l) for l in open(ROOT / "data/generated/sft_extra.jsonl")][:4]
    preds = tmp_path / "preds"
    preds.mkdir()
    recs = []
    for i, it in enumerate(items):
        ans = "unpredictable" if not it["predictable"] else it["reference_value"]
        if i == 0:  # one wrong numeric answer
            ans = 1e9
        line = json.dumps({"answer": ans, "units": it["units"], "confidence": 85})
        tr = f"plan\n```python\ncheck(answer, P)\n```\n```output\nRESULT {{}}\n```\nThe answer.\n{line}"
        recs.append(dict(id=it["id"], sample=0, output=f"The answer.\n{line}", transcript=tr, ran=True, run_ok=True))
    (preds / "sft_extra.shard0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    v6 = tmp_path / "v6.jsonl"
    v6.write_text(json.dumps(dict(id="x", prompt="p", completion="c")) + "\n")
    out = tmp_path / "v7.jsonl"
    subprocess.run([sys.executable, str(ROOT / "scripts/build_sft_v7.py"), "--preds", str(preds), "--v6", str(v6),
                    "--out", str(out), "--repeat", "1"], check=True, capture_output=True)
    rows = [json.loads(l) for l in open(out)]
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert len(rows) == 1 + summary["added"] == 5
    for r in rows[1:]:
        assert "```python" in r["completion"] and "tested program" in r["completion"]
        last = json.loads(r["completion"].splitlines()[-1])
        cls = "abstain" if last["answer"] == "unpredictable" else "answer"
        assert last["confidence"] == summary["confidence"][cls]

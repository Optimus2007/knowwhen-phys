"""Stage the public copy of KnowWhen-Phys-Bench in a local folder. Uploads nothing.

    python scripts/stage_bench_release.py [--out outputs/release/knowwhen-phys-bench]

Drops the generator's own worked answers (reasoning, reasoning_core, response,
confidence) and the attempts counter. They are in the style the model was
trained on, so leaving them out of the public files keeps anyone from training
on the test answers by accident, and the scorer does not need them. Then
checks that every item still matches the frozen manifest and that the scorer
gives the same result on the public copy for a saved set of model outputs.
params, gold and reference_value are stored as JSON strings in the public copy.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.score import score_item  # noqa: E402
from src.gen.leakage import canonical, sha  # noqa: E402

SPLITS = ["test_id", "test_ood_params", "test_ood_systems"]
DROP = ["reasoning", "reasoning_core", "response", "confidence", "attempts"]
# these change type from item to item (params per system, answers that are numbers, yes/no or "unpredictable"),
# which the Hugging Face datasets loader cannot cast to one schema, so the public copy stores them as JSON strings
AS_JSON = ["params", "gold", "reference_value"]


def to_public(it):
    return {k: json.dumps(v, ensure_ascii=False) if k in AS_JSON else v for k, v in it.items() if k not in DROP}


def from_public(p):
    return {k: json.loads(v) if k in AS_JSON else v for k, v in p.items()}
CHECK_PREDS = ROOT / "outputs/kaggle/ft-sft-r5/preds/Qwen3.5-4B+kwp-adapter-sft-r5__zero"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/release/knowwhen-phys-bench"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "bench/manifest.json").read_text())
    for s in SPLITS:
        items = [json.loads(l) for l in open(ROOT / f"bench/{s}.jsonl") if l.strip()]
        public = [to_public(it) for it in items]
        decoded = [from_public(p) for p in public]
        want = manifest["splits"][s]["items"]
        assert {p["id"] for p in decoded} == set(want), s
        assert all(sha(canonical(p)) == want[p["id"]] for p in decoded), f"{s}: hash mismatch"
        (out / f"{s}.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in public))
        if CHECK_PREDS.exists():
            full, pub = {it["id"]: it for it in items}, {p["id"]: p for p in decoded}
            preds = [json.loads(l) for f in sorted(CHECK_PREDS.glob(f"{s}*.jsonl")) for l in open(f) if l.strip()]
            same = all(score_item(full[p["id"]], p["output"]) == score_item(pub[p["id"]], p["output"]) for p in preds)
            assert same, f"{s}: scores differ on the public copy"
            print(f"{s}: {len(public)} items, hashes match, scores identical on {len(preds)} saved outputs")
        else:
            print(f"{s}: {len(public)} items, hashes match")
    shutil.copy(ROOT / "bench/manifest.json", out / "manifest.json")
    card = (ROOT / "docs/release/DATASET_CARD.md").read_text()
    (out / "README.md").write_text(card)
    print("fields kept:", sorted(public[0].keys()))
    print("staged in", out)


if __name__ == "__main__":
    main()

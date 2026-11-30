"""Run Adaptive Data on the 5,000 row SFT slice (approved budget: 50 credits).

    python scripts/adaption_adapt.py

Uploads data/adaption/sft_slice5k.jsonl, re-quotes the cost and only launches
if the quote is within MAX_CREDITS. Uses an idempotency key so a retry cannot
start a second paid run. Saves ids to outputs/adaption/adapt_run.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from adaption_estimate import BLUEPRINT, MAPPING, dump  # noqa: E402  (also loads .env)
from adaption import Adaption  # noqa: E402

SLICE = ROOT / "data/adaption/sft_slice5k.jsonl"
MAX_CREDITS = 50
IDEMPOTENCY_KEY = "knowwhen-phys-sft-slice5k-v1"
RECIPES = dict(recipes=dict(prompt_rephrase=True, deduplication=True, reasoning_traces=False))
BRAND = dict(blueprint=BLUEPRINT, length="concise")


def main():
    c = Adaption()
    log = ROOT / "outputs/adaption/adapt_run.json"
    state = json.loads(log.read_text()) if log.exists() else {}
    if "dataset_id" not in state:
        up = dump(c.datasets.upload_file(SLICE, name="knowwhen-phys-sft-slice5k-v1"))
        state["dataset_id"] = up.get("dataset_id") or up.get("id")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(state, indent=1))
    ds = state["dataset_id"]
    print("dataset", ds, dump(c.datasets.wait_for_completion(ds, timeout=1800)))
    kw = dict(dataset_id=ds, column_mapping=MAPPING, recipe_specification=RECIPES, brand_controls=BRAND)
    est = dump(c.datasets.adapt(**kw, estimate=True))
    print("quote:", est["estimated_credits_consumed"], "credits,", est["estimated_minutes"], "min")
    if est["estimated_credits_consumed"] > MAX_CREDITS:
        sys.exit(f"quote above the approved {MAX_CREDITS} credits, not launching")
    run = dump(c.datasets.adapt(**kw, job_specification=dict(idempotency_key=IDEMPOTENCY_KEY)))
    state.update(quote=est, run=run)
    log.write_text(json.dumps(state, indent=1, default=str))
    print("launched:", json.dumps(run, default=str))


if __name__ == "__main__":
    main()

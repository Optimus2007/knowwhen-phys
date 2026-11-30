"""Upload the SFT data to Adaption and get credit estimates. Launches nothing paid.

    python scripts/adaption_estimate.py [--dataset-id ID]

Steps: upload data/adaption/sft_upload.jsonl (or reuse --dataset-id), wait
for ingestion, then call datasets.adapt(estimate=True) for each recipe
option below, plus autoscientist.list_models and recommend_hyperparams.
Results are saved to outputs/adaption/estimate.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from adaption import Adaption  # noqa: E402

UPLOAD = ROOT / "data/adaption/sft_upload.jsonl"
MAPPING = dict(prompt="prompt", completion="completion")
BLUEPRINT = (
    "Keep every number, unit, yes/no answer and the word unpredictable exactly as in the original completion. "
    "Keep the final line as one JSON object with the keys answer, units and confidence, unchanged. "
    "Keep the reasoning short and in plain words.")
OPTIONS = {
    "rephrase_only": dict(recipes=dict(prompt_rephrase=True, deduplication=False, reasoning_traces=False)),
    "rephrase_dedup": dict(recipes=dict(prompt_rephrase=True, deduplication=True, reasoning_traces=False)),
    "platform_defaults": None,
}


def dump(x):
    return x.model_dump() if hasattr(x, "model_dump") else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", default=None)
    a = ap.parse_args()
    client = Adaption()
    out = dict()
    if a.dataset_id:
        ds_id = a.dataset_id
    else:
        up = client.datasets.upload_file(UPLOAD, name="knowwhen-phys-sft-v1")
        out["upload"] = dump(up)
        ds_id = out["upload"].get("dataset_id") or out["upload"].get("id")
        print("uploaded, dataset id:", ds_id, flush=True)
    status = client.datasets.wait_for_completion(ds_id, timeout=1800)
    out["status"] = dump(status)
    print("status:", out["status"], flush=True)
    out["estimates"] = {}
    for name, spec in OPTIONS.items():
        kw = dict(dataset_id=ds_id, column_mapping=MAPPING, estimate=True,
                  brand_controls=dict(blueprint=BLUEPRINT, length="concise"))
        if spec:
            kw["recipe_specification"] = spec
        try:
            est = dump(client.datasets.adapt(**kw))
        except Exception as e:  # keep going so every option gets priced
            est = dict(error=repr(e))
        out["estimates"][name] = est
        print(name, json.dumps(est, default=str)[:600], flush=True)
    try:
        out["models"] = dump(client.autoscientist.list_models())
    except Exception as e:
        out["models"] = dict(error=repr(e))
    print("models:", json.dumps(out["models"], default=str)[:1500], flush=True)
    for m in ["Qwen/Qwen3.5-4B", None]:
        try:
            kw = dict(dataset_id=ds_id) | (dict(model=m) if m else {})
            out[f"hyperparams_{m}"] = dump(client.autoscientist.recommend_hyperparams(**kw))
        except Exception as e:
            out[f"hyperparams_{m}"] = dict(error=repr(e))
        print("hyperparams", m, json.dumps(out[f"hyperparams_{m}"], default=str)[:800], flush=True)
    path = ROOT / "outputs/adaption/estimate.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(dataset_id=ds_id, **out), indent=1, default=str))
    print("saved", path)


if __name__ == "__main__":
    main()

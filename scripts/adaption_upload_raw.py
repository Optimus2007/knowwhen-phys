"""Upload a finished SFT file to Adaption without any processing (processing_mode raw).

    python scripts/adaption_upload_raw.py data/adaption/sft_train_v2.jsonl --name knowwhen-phys-sft-v2

Raw uploads cost no credits (the balance did not move for the v1 upload). Saves
the dataset id and the final status to outputs/adaption/raw_upload_<name>.json.
Refuses to upload the same name twice.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from adaption_estimate import MAPPING, dump  # noqa: E402  (also loads .env)
from adaption import Adaption  # noqa: E402

PAIRS = {"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--name", required=True)
    ap.add_argument("--pairs", action="store_true", help="preference pairs: prompt, chosen, rejected columns")
    a = ap.parse_args()
    log = ROOT / "outputs/adaption" / f"raw_upload_{a.name}.json"
    if log.exists():
        sys.exit(f"{a.name} was already uploaded, see {log}")
    c = Adaption(max_retries=5)
    up = dump(c.datasets.upload_file(Path(a.path), name=a.name, processing_mode="raw",
                             column_mapping=PAIRS if a.pairs else MAPPING))
    ds = up.get("dataset_id") or up.get("id")
    log.write_text(json.dumps(dict(dataset_id=ds, upload=up), indent=1, default=str))
    status = dump(c.datasets.wait_for_completion(ds, timeout=1800))
    log.write_text(json.dumps(dict(dataset_id=ds, upload=up, status=status), indent=1, default=str))
    print(json.dumps(dict(dataset_id=ds, status=status), indent=1, default=str))


if __name__ == "__main__":
    main()

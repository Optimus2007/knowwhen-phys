"""Print counts and random samples for every split, and write small sample files.

    python scripts/show_samples.py            # 10 samples per split
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "test_id": ROOT / "bench/test_id.jsonl",
    "test_ood_params": ROOT / "bench/test_ood_params.jsonl",
    "test_ood_systems": ROOT / "bench/test_ood_systems.jsonl",
    "val": ROOT / "data/generated/val.jsonl",
    "sft": ROOT / "data/generated/sft.jsonl",
    "dpo": ROOT / "data/generated/dpo_pairs.jsonl",
}


def main(k=10, out_dir=ROOT / "data/samples"):
    out_dir.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(0)
    for name, path in FILES.items():
        if not path.exists():
            print(f"## {name}: missing")
            continue
        rows = [json.loads(l) for l in open(path)]
        if name == "dpo":
            kinds = Counter(r["rejected_type"] for r in rows)
            print(f"## {name}: {len(rows)} pairs, rejected types {dict(kinds)}")
        else:
            unp = sum(r["gold"]["answer"] == "unpredictable" for r in rows)
            yn = Counter(r["gold"]["answer"] for r in rows if r["gold"]["answer"] in ("yes", "no"))
            print(f"## {name}: {len(rows)} items, unpredictable {unp} ({100 * unp / len(rows):.1f}%), "
                  f"yes {yn['yes']}, no {yn['no']}, systems {len(set(r['system'] for r in rows))}")
        sample = rnd.sample(rows, min(k, len(rows)))
        with open(out_dir / f"{name}_sample.jsonl", "w") as f:
            for r in sample:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"samples written to {out_dir}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)

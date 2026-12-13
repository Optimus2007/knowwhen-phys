#!/bin/sh
# Build the private Kaggle dataset with the eval kit. Usage: sh gpu_eval/build_kit.sh <out_dir>
set -e
OUT=$1; rm -rf "$OUT"; mkdir -p "$OUT/src/eval" "$OUT/bench" "$OUT/data/generated"
cp src/__init__.py "$OUT/src/"; cp src/eval/*.py "$OUT/src/eval/"
cp bench/*.jsonl bench/manifest.json "$OUT/bench/"; cp data/generated/val.jsonl data/generated/sft_pool.jsonl "$OUT/data/generated/"
cat > "$OUT/dataset-metadata.json" <<J
{"title": "knowwhen-phys-evalkit", "id": "optimus2005/knowwhen-phys-evalkit", "licenses": [{"name": "other"}]}
J

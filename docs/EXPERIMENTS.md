# Experiments

Every Adaption job is logged here: config, dataset ID, job ID, platform win rate and credits used. Estimates are marked as estimates.

## 2026-11-30: SFT data upload and cost quotes (no credits spent)

* Uploaded `data/adaption/sft_upload.jsonl` (20,000 rows, prompt and completion columns, leakage check passed) as dataset `knowwhen-phys-sft-v1`, id `bb25256e-77e9-4ba9-9694-4e7ba6a23149`. Status after upload: awaiting_input.
* `datasets.adapt(estimate=True)` quotes, with a blueprint that tells the pipeline to keep every number and the final JSON line unchanged:

| rows | recipes | estimated credits | estimated minutes |
|---|---|---|---|
| 20,000 | prompt rephrase only | 200 | 260 |
| 20,000 | prompt rephrase and deduplication | 200 | 260 |
| 20,000 | platform defaults | 200 | 260 |
| 10,000 | prompt rephrase and deduplication | 100 | 135 |
| 5,000 | prompt rephrase and deduplication | 50 | 73 |
| 2,000 | prompt rephrase and deduplication | 20 | 35 |

  So Adaptive Data costs 1 credit per 100 rows here, whatever the recipe.
* AutoScientist has no estimate endpoint and the docs publish no training price. The API does not return the credit balance for text datasets either.
* `autoscientist.list_models()` includes `Qwen/Qwen3.5-4B` with methods sft and dpo, LoRA or full fine tuning, and reasoning support.

## 2026-11-30: Adaptive Data run 1 on a 5,000 row SFT slice (approved, 50 credits)

* Slice: 5,000 rows sampled at random (seed 5000) from the 20,000 SFT rows. 11.9% unpredictable, all 7 train systems. Leakage check passed. File `data/adaption/sft_slice5k.jsonl`.
* Source dataset `c1906e88-d18e-4452-8c24-8d4e374dbb0b`. Output dataset `b37fc255-760e-44af-8624-172c3b9dde3e`, run `dataset-b37fc255-760e-44af-8624-172c3b9dde3e-1796032320489`.
* Recipes: prompt rephrase and deduplication on, reasoning traces off. Brand controls: length concise, blueprint telling the pipeline to keep every number, unit, yes/no, "unpredictable" and the final JSON line unchanged.
* Quote before launch: 50 credits, 73 minutes. Actual credits used: to be read from the app.
* Plan for the output: check every row against the simulator gold and drop rows whose answer changed.

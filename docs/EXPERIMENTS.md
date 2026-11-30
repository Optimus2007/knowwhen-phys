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
* Result (2026-11-30 17:45): run succeeded, 5,000 rows returned with columns prompt, completion, enhanced_prompt, enhanced_completion, persona_injection. The pipeline added a "senior physics professor" persona and restructured prompts into headed sections with numbered instructions. Adaption's API was down (HTTP 503) for part of the wait, and the run finished anyway.
* Checked with `scripts/validate_adapted.py`:
  * Adapted completions are not usable as training targets. Only 191 of 5,000 kept the exact answer, the confidence and a clean JSON line. The rewriter rounds answers (0.9052 to 0.905), sets its own confidence (90 to 95 in the example I read) and in 393 rows breaks the JSON line. Confidence is the thing this project calibrates, so I do not let the rewriter set it.
  * Adapted prompts are usable. 4,317 of 5,000 keep exactly the same scenario numbers once numbered list markers are ignored. The 683 rejects include real damage (a dropped value, "1,510,000" turned into "510") and some harmless additions (example JSON values in the instructions). I reject all of them.
* Final SFT set `data/adaption/sft_train_v1.jsonl`: 20,000 rows, each scenario once. 4,317 use the Adaption rephrased prompt with the original simulator completion, 15,683 are unchanged. 12% unpredictable. Leakage check passed.

## 2026-11-30: raw upload of the final SFT set (approved)

* Uploaded `data/adaption/sft_train_v1.jsonl` with processing_mode raw (prompt and completion columns). Dataset `91e92855-8acc-4a0a-8641-2787870f253b`, status succeeded, 20,000 rows. Credits used: to be read from the app.
* `autoscientist.recommend_hyperparams(model="Qwen/Qwen3.5-4B")`: LoRA, r 16, alpha 32, dropout 0, all linear modules, 1 epoch, learning rate 1e-5, cosine schedule with 10% warmup, batch size "max", train_on_inputs false.
* `get_best_launch_config`: none yet.

## 2026-11-30: AutoScientist run sft_r1 (approved)

* Balance before launch: 600 credits (owner read it in the app). This also confirms the Adaptive Data run cost exactly its 50 credit quote and the raw upload was free.
* Config: dataset `91e92855-8acc-4a0a-8641-2787870f253b`, model `Qwen/Qwen3.5-4B`, training_method instruction, data_format chat, max_iterations 1, learning rate 1e-4 (platform suggested 1e-5), all other hyperparameters from the platform (LoRA r 16, alpha 32, 1 epoch, cosine).
* Run id `bb365043-8f88-4a22-acf0-0931511836fb`, launched 2026-11-30 12:56 UTC, status running.
* Purpose: measure the real credit cost of one 4B SFT iteration, then evaluate the adapter on KnowWhen-Phys-Bench.
* Result: succeeded 2026-11-30, 1 iteration, platform win rate 0.338 (target 0.7). Best hyperparameters as configured: LoRA r 16, alpha 32 on q, k, v, o, gate, up and down projections, learning rate 1e-4, 1 epoch. Training loss 1.78 to 0.16 over 65 steps, eval loss 0.158 at the end, no NaN batches.
* Adapter: 82 MB zstd tar, base `togethercomputer/Qwen3.5-4B`, 128 LoRA modules (MLP in all 32 layers, attention projections in the 8 full attention layers). Keys use the multimodal layout `model.language_model.layers`. Kept in `outputs/adapters/sft_r1` and in the private Kaggle dataset `optimus2005/kwp-adapter-sft-r1`.
* Credits used: balance read in the app after the run was still 600 (owner, 2026-11-30). So this run cost nothing so far, or the charge has not posted yet. I will read the balance again later.
* Own benchmark eval: Kaggle kernel `kwp-ft-sft-r1`, same first 300 items per split as the baselines, zero shot.
* Result on our bench (Kaggle T4 x2, 2026-12-01, about 13 minutes, adapter load check passed: 128 lora_B tensors, none all zero). Full table with paired bootstrap CIs in `docs/results/sft_r1_vs_base.md`. Pooled over the 900 items, new minus 4B zero shot base:
  * Better: false abstain 0.34 to 0.08, ECE 0.64 to 0.50, Brier 0.62 to 0.44, valid JSON 0.95 to 1.00, abstain F1 0.24 to 0.35. Outputs hit the 1024 token limit in 0 to 1% of items (base 62 to 66%).
  * Worse: accuracy 0.31 to 0.26, accuracy on predictable items 0.28 to 0.24, abstain recall 0.81 to 0.47, AURC 0.65 to 0.71.
  * test_ood_systems is where it breaks: abstain recall 0.95 to 0.16. It never abstained on the 7 chaotic double pendulum angle items or the 5 chaotic acrobot items.
* What I read in the outputs:
  * The traces are too short to do the arithmetic. Example: rocket ideal delta v, the model writes the right formula and the right numbers, then states 2400 m/s instead of 3442. Rocket ideal_dv went from 5/5 to 0/5 on test_id, coupled fast mode frequency from 17/20 to 4/20.
  * It learned to say "I integrate the equations of motion" and then print a number it cannot have computed. Our training traces contain that sentence for items without a closed form, so this is my data's fault.
  * Abstention follows system and question type, not the dynamics: it abstains on every driven pendulum omega item, predictable or not, and on only 1 of the 60 double pendulum items.
  * Confidence collapsed to a few values: 59% of answers at 70 to 79 and 31% at 90 or more.
* Conclusion: one SFT pass taught the format and cut overconfident refusals, but on these items it costs accuracy and does not transfer the idea of chaos to new systems. The next run needs better traces, not more iterations on the same data.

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

## 2026-12-01: sft_r1 on the validation split, and version 2 traces

* Eval of the sft_r1 adapter on all 1000 val items (`data/generated/val.jsonl`, same 7 systems as training, never trained on). Kaggle kernel `kwp-ft-sft-r1-val`, free. Accuracy 0.28, accuracy on predictable items 0.24, abstain recall 0.57, false abstain 0.09, abstain precision 0.43, ECE 0.48, Brier 0.42, valid JSON 1.00. So run 1 is weak even on the systems it was trained on.
* Accuracy per question type (`outputs/results/conf_table_sft_r1_val.json`): 0 to 16% on every numeric item without a closed form, 0% on orbit period, apoapsis and pendulum max height, 6% on rocket ideal delta v, 37 to 75% on yes/no items. An "unpredictable" answer was right 35 to 60% of the time. Run 1 was trained to say 50 to 90 on most of these.
* Version 2 traces (`src/gen/traces_v2.py`, `scripts/build_sft_v2.py`), same 20,000 prompts and answers as `sft_train_v1.jsonl`:
  * Claims of integration, simulation or numerical search are rewritten as estimates, and numeric items without a closed form end with "I cannot do this exactly by hand, so this number is a rough estimate."
  * The rocket equation shows each step (mass ratio, its log, Isp g0, product).
  * The sentence about predictability uses only cues the model can compute from the prompt: energy against the threshold for going over the top (84% of unpredictable pendulum items are within 10% of it, against 9% of predictable ones), eccentricity (above 0.9 for every unpredictable orbit period and apoapsis item), how many periods or orbits ahead the question asks, and strong periodic driving. Version 1 quoted ensemble spreads and Lyapunov rates from the simulator, which the model cannot know.
  * Confidence target per system, question type and class = sft_r1 accuracy on val, pulled toward a prior by method with 10 pseudo counts (`scripts/conf_table.py`). For "unpredictable" targets it is the share of sft_r1's "unpredictable" answers on that question type that were right. This is a target for the next model measured on the previous one, so if run 2 gets more accurate it will be underconfident, which the next round can correct.
* Result file `data/adaption/sft_train_v2.jsonl`: 20,000 rows, 2,398 unpredictable, no integration claims left, leakage check passed, confidences spread from 5 to 95.

## 2026-12-01: AutoScientist run sft_r2 (approved)

* Balance before launch: 600 credits (owner read it in the app). Run 1 had not changed it.
* Raw upload of `data/adaption/sft_train_v2.jsonl`: dataset `c490acfb-755d-4a4e-b6de-040c6fbf6b54`, succeeded, 20,000 rows.
* Config: identical to sft_r1 except the dataset (Qwen/Qwen3.5-4B, instruction, chat, 1 iteration, learning rate 1e-4, platform defaults otherwise), so any change in results comes from the version 2 traces.
* Run id `f1d849ef-20dd-4749-bd22-ed77902955f7`, launched 2026-12-01 14:48 UTC, status running.
* Result: succeeded 2026-12-01 15:46 UTC, 1 iteration, platform win rate 0.142 (run 1: 0.338). Hyperparameters as configured. Adapter: base `togethercomputer/Qwen3.5-4B`, r 16, alpha 32, 128 LoRA modules, none all zero. Kept in `outputs/adapters/sft_r2` and the private Kaggle dataset `optimus2005/kwp-adapter-sft-r2`.
* The platform win rate fell, but the platform's judge does not know our gold answers, and run 2 is trained to call its numeric answers rough estimates with low confidence. Our own bench decides.
* Own bench eval: Kaggle kernels `kwp-ft-sft-r2` (first 300 per test split) and `kwp-ft-sft-r2-val` (1000 val items).
* Test result (first 300 per split, table in `docs/results/sft_r2_vs_base.md`). Pooled, base then run 2: ECE 0.64 to 0.18 (run 1: 0.50), Brier 0.62 to 0.20, false abstain 0.34 to 0.10, abstain F1 0.24 to 0.38, accuracy 0.31 to 0.24, abstain recall 0.81 to 0.58. Against run 1 on the same items, ECE drops by 0.29 to 0.35 on every split, AURC improves on test_id (−0.09) and test_ood_systems (−0.07), accuracy on predictable items is within noise (−0.01 to −0.04). ECE per split: 0.11, 0.16, 0.25.
* Credits: balance after run 2 still 600 (owner read it in the app, 2026-12-01). Two 1 iteration SFT runs on the 4B and two raw uploads have cost nothing visible so far. The only charge so far is the 50 credit Adaptive Data run.
* Val result (1000 items, kernel `kwp-ft-sft-r2-val`), run 1 then run 2: accuracy 0.28 to 0.30, accuracy on predictable items 0.24 to 0.25, abstain recall 0.57 to 0.69, false abstain 0.09 to 0.11, ECE 0.48 to 0.12, Brier 0.42 to 0.18, AURC 0.65 to 0.54. Table per question type in `outputs/results/conf_table_sft_r2_val.json`.
* The clearest single change: rocket ideal delta v went from 1/17 to 17/17 on val, the one closed form question where version 2 writes out every arithmetic step. Other closed form questions without written steps stayed near zero (orbit period, apoapsis, pendulum max height). Biggest drop: driven pendulum compare_drive, 9/17 to 1/17.

## 2026-12-02: version 3 traces and AutoScientist run sft_r3 (approved by the owner before sleeping)

* Version 3 = version 2 plus written out arithmetic (`src/gen/steps.py`) for 8 closed form question types: orbit period, apoapsis, crashes and escapes (radius, energy, a, h, e, then the answer), pendulum energy, max height and over the top (cos of the angle, each term, their sum), spring period (wn, zeta, damped frequency, period). Motivation: in run 2 the one fully stepped question (rocket ideal delta v) went to 17/17 on val while the others stayed near 0. Every stepped trace is recomputed from the parameters and must match the simulator answer to 0.1%. All 3,207 predictable rows of these types matched.
* Confidence targets from sft_r2 on val (`outputs/results/conf_table_sft_r2_val.json`), except the 8 newly stepped types, which get 75. Their measured accuracy came from a model trained without the steps, so it would teach underconfidence on exactly the items the steps should fix. 75 is my assumption, to be replaced by run 3's measured accuracy.
* File `data/adaption/sft_train_v3.jsonl`: same 20,000 prompts and answers, 2,398 unpredictable, no integration claims, leakage check passed.
* Run config: identical to sft_r1 and sft_r2 except the dataset.
* Raw upload of `data/adaption/sft_train_v3.jsonl`: dataset `0956fbd0-72db-459b-b2d8-8c8a26f65f5b`, succeeded, 20,000 rows. Owner approved the launch. Run id `ab14fb45-e99e-4a18-a3ee-14f0d9ff4691`, launched 2026-12-01 18:45 UTC, status running.
* Result: succeeded 2026-12-01 19:21 UTC, platform win rate 0.159. Adapter: 128 LoRA modules, none all zero, in `outputs/adapters/sft_r3` and the private Kaggle dataset `optimus2005/kwp-adapter-sft-r3`. Bench evals: kernels `kwp-ft-sft-r3` (test) and `kwp-ft-sft-r3-val`.
* Test result (first 300 per split, `docs/results/sft_r3_vs_base.md`). Pooled, base then run 3: ECE 0.64 to 0.15, Brier 0.62 to 0.17, AURC 0.65 to 0.56, false abstain 0.34 to 0.10, abstain F1 0.24 to 0.39, accuracy 0.31 to 0.27. Against run 2 on the same items: accuracy on predictable items +0.05 on test_id and test_ood_params (CIs from 0.00 to +0.09 and +0.10), AURC better by 0.10 and 0.11 there, test_ood_systems unchanged within noise.
* Val result (1000 items), run 2 then run 3: accuracy 0.30 to 0.37, accuracy on predictable items 0.25 to 0.32, abstain recall 0.69 to 0.75, ECE 0.12 to 0.06, Brier 0.18 to 0.16, AURC 0.54 to 0.43.
* Stepped question types on val, run 2 then run 3: orbit period 0/16 to 16/16, escapes 11/19 to 19/19, crashes 13/19 to 15/19, pendulum max height 0/23 to 17/23, energy 0/23 to 11/23, over the top 16/22 to 22/22, spring period 13/22 to 20/22. Orbit apoapsis stayed broken (2/19 to 0/19): the model copies every step until e = sqrt(1 + 2 E h^2/GM^2), a single step with numbers near 1e9 and 1e11, and gets that term wrong. Next version splits it into two smaller steps: p = h^2/GM, then e from p/a (e^2 is one minus p/a).

## 2026-12-02: version 4 traces

* Same as version 3 except the eccentricity step for orbits: h^2, then p = h^2/GM, then p/a, then e. Every stepped row still matches the simulator answer to 0.1%. Periapsis for the crash question is now p/(1 + e).
* Confidence targets from sft_r3 on val (`outputs/results/conf_table_sft_r3_val.json`), which was trained with the steps, so the measured accuracy now fits the stepped traces. Only apoapsis and crashes, whose steps changed, get the assumed 75.
* File `data/adaption/sft_train_v4.jsonl`: same 20,000 prompts and answers, 2,398 unpredictable, leakage check passed.
* Raw upload: dataset `d98a8cda-b521-4dfb-affb-f3a97d814569`, 20,000 rows. Config `sft_r4` added. Owner approved the launch: run id `d7a5d380-a14e-4d16-91aa-850cf4af4144`, launched 2026-12-02 03:17 UTC.

## 2026-12-02: version 5 draft, hand approximations for questions without a closed form (free, not uploaded)

* Background: `reports/` (local) holds a literature review. Its main points for this step: train the answer the trace can actually produce, not an exact value it cannot reach, and give confidence per item, not per question type.
* `src/gen/approx.py` adds approximations the model can carry out by hand:
  * Projectile with quadratic drag: vertical and horizontal motion each as one dimensional quadratic drag (closed forms with atan, acosh, ln, cosh), coupling ignored. Used for max height, flight time, range, height at t, clears wall and compare angles.
  * Simple pendulum angle at t: amplitude from energy, period from the series 1 + A^2/16 + 11 A^4/3072, then a sinusoid.
* Measured on the 20,000 SFT rows, share inside the scoring tolerance: projectile flight time 0.88, max height 0.88, height at t 0.84, range 0.73, clears wall 0.91, compare angles 0.98; pendulum angle 0.64 overall. All of them depend on one quantity the model can compute: v0/vt for projectiles (flight time 1.00 below v0/vt = 0.75, 0.30 above 1.5), amplitude for the pendulum (33/33 below 30 deg, 106/106 from 30 to 60 deg, 11/80 above 120 deg).
* In version 5 these 2,659 rows answer with the approximation's own value. Their confidence is the measured share inside the tolerance for that question type and bin (5 pseudo counts toward the type rate), times 0.85. 0.85 is about the share of stepped closed form questions sft_r3 carried out correctly on val, which I use as the chance the model executes the steps right. That factor is an assumption to be replaced by measurement.
* Effect on labels: 41 of 756 yes/no approximation rows now disagree with the simulator, and 391 of 1,903 numeric approximation rows are outside the tolerance. Those rows teach a method that is sometimes wrong, with the confidence saying how often.
* Not yet done: rocket ascent (a no drag approximation is inside the tolerance only 12 to 18% of the time, so rockets keep the old low confidence estimate), cartpole, driven pendulum.

## 2026-12-02: extra chaotic training systems (free, not uploaded)

* `src/gen/q_extra.py` adds two training only systems with chaotic and regular parameter windows: a driven, damped double well (Duffing) and an elastic pendulum near and away from the 2:1 stretch to swing resonance. Neither is a held out system. TRAIN_SYSTEMS and the test splits are unchanged; the new rows live in a separate split `sft_extra` (seed 5001).
* Generated 3,000 items, 1,200 unpredictable (rebalanced to 40%), 0 near duplicates of test items.
* The predictability sentence for the chaotic systems now names a general rule (a nonlinear system that is driven or has two or more coupled motions can be chaotic, and more natural periods ahead means less predictable) plus the system's own cue. Labels still come from the simulator ensemble; the trace never quotes simulator numbers.
* Version 5 draft (`data/adaption/sft_train_v5.jsonl`): version 4 plus the approximations plus these 3,000 rows. 23,000 rows, 3,598 unpredictable, leakage check passed. Not uploaded.

## 2026-12-02: sampling pass prepared (free, Kaggle)

* Goal from the literature review: confidence targets per item instead of per question type (a fine tuned model only says confidence values it saw in training, and per type targets give it a handful).
* `data/generated/sft_pool.jsonl`: 1,540 items, 35 per question type, drawn from the dpo split, which no run has trained on, so accuracy is not inflated by memorization. 138 unpredictable.
* `src/eval/run_hf.py --samples K` samples K answers per item (temperature 0.8, top_p 0.95). Plan: K = 6 with the newest adapter, then per item target = share of correct samples, pulled toward the question type rate.
* sft_r4 result: succeeded 2026-12-02, platform win rate 0.103. Adapter 128 LoRA modules, none all zero, private Kaggle dataset `optimus2005/kwp-adapter-sft-r4`. Evals: `kwp-ft-sft-r4` (test), `kwp-ft-sft-r4-val`, then the sampling pass `kwp-sample-r4` (1,540 pool items x 6 samples).
* sft_r4 test result (first 300 per split, `docs/results/sft_r4_vs_base.md`). Pooled, base then run 4: ECE 0.64 to 0.12, Brier 0.62 to 0.16, AURC 0.65 to 0.56, false abstain 0.34 to 0.04, accuracy on predictable items 0.28 to 0.27, abstain recall 0.81 to 0.28. Against run 3: predictable accuracy +0.02 to +0.05, ECE and AURC within noise, abstain recall down on every split (test_id by 0.59, CI 0.33 to 0.83).
* sft_r4 val result, run 3 then run 4: accuracy on predictable items 0.32 to 0.37, ECE 0.06 to 0.04, Brier 0.16 to 0.13, AURC 0.43 to 0.41, false abstain 0.12 to 0.03, abstain recall 0.75 to 0.28. Orbit apoapsis 0/19 to 15/19 and crashes 15/19 to 17/19, so the smaller eccentricity step worked.
* Why abstention fell: not the hyperparameters (identical, 69 vs 70 steps, final eval loss 0.127 vs 0.121) and hardly the data (unpredictable rows: same 2,398 rows and traces, mean confidence 54.6 vs 54.1). My reading, not tested: on chaotic systems the answer and "unpredictable" are close to a tie for the model, so the threshold moves between runs. Run 4 abstains much less and also wrongly abstains much less. This needs a training signal aimed at the decision itself, such as DPO pairs of "unpredictable" against an answer on the same prompt.
* Best model so far is a trade off: run 3 for abstention (test recall 0.61), run 4 for accuracy and calibration.

## 2026-12-02: preference pairs for abstention (built locally, not uploaded)

* `scripts/build_dpo.py` makes three kinds of pair. Abstain: an unpredictable item where chosen says "unpredictable" and rejected has the same working but claims the motion is regular and gives the nominal value. Commit: a predictable item where chosen answers and rejected gives up. Conf: same text and answer, confidence 40 points off the measured target, so DPO does not drift toward overconfidence.
* Prompts come from the dpo split (13,000 items, never trained on) and a new split `dpo_abstain` (seed 6001, training and extra systems, rebalanced toward unpredictable items), because the dpo split is only about 4% unpredictable.
* Confidence targets come from the run 4 val table and the approximation table. Per item targets from the sampling pass are not in yet.
* Built `data/adaption/dpo_pairs_v1.jsonl`: 18,992 pairs (2,772 abstain, 2,632 commit, 13,588 conf). `dpo_abstain` gave 6,000 items, 1,292 unpredictable. My first mix had 7,639 commit pairs against 2,772 abstain, which would push the model further away from abstaining, so the commit share is now 0.16, giving about as many commit pairs as abstain pairs. 8 prompts that also appear in SFT v5 are dropped. Leakage check against the test sets passed.

## 2026-12-02: alignment run 1 (launched with the owner's OK)

* Dataset: `dpo_pairs_v1` raw preference upload, id f4003ba3-fb79-40c8-ab74-8b1eef6a4a78, 18,992 rows, upload succeeded.
* Run: align_r1, id 2ac544db-0234-4b07-ba2b-27268c0f7cdf, Qwen/Qwen3.5-4B, training_method read back as "alignment" (SFT on chosen, then DPO), 1 iteration, learning rate 1e-4, batch size max. Balance before launch: 600.
* First launch attempt failed with 400 because a raw upload renames its columns, so `column_mapping` with the original names does not match. Launching without it worked, as for the SFT runs.
* Confidence targets in this set come from the run 4 val table; the per item targets from the sampling pass were not ready.
* align_r1 result: succeeded, platform win rate 0.117. Balance afterwards still 600 (owner checked), so this run also cost nothing visible. Adapter 128 LoRA modules, none all zero. The trainer log shows 2,330 DPO steps with preference loss falling from 0.693 to about 0.00003 and reward accuracy 1.0, but the log probability of the chosen answers fell from about −44 to −73 and the approximate KL to the reference grew to 444 (chosen) and 4,828 (rejected). Learning rate 1e-4 is high for DPO. This pattern can mean the model drifted; the evals decide. Evals: `kwp-ft-align-r1` (test) and `kwp-ft-align-r1-val`.

## 2026-12-02: sampling pass with run 4 (Kaggle, free)

* 1,540 pool items x 6 samples (temperature 0.8, top_p 0.95), all 9,240 outputs scored. Predictable accuracy 0.367, abstain rate on unpredictable items 0.339, false abstain rate 0.017.
* Per item targets carry real information. Predicting the share correct in samples 4 to 6 from samples 1 to 3: Brier 0.0535 using the question type rate, 0.0614 using the item's own three samples, 0.0425 blending the two (weight 4 on the type rate), a 21% drop. The within type correlation between the two halves is 0.45.
* On the 138 unpredictable items, run 4 never abstained on 51, always on 12, and sometimes on 75. So for most chaotic items the choice really is close to a coin flip, which fits the drop in abstain recall from run 3 to run 4.
* Targets written to `outputs/results/item_conf_r4.json` (587 items had mixed samples).
* align_r1 val result (all 1,000 val items), run 4 then alignment run 1: strict JSON 1.00 to 0.07, predictable accuracy 0.37 to 0.25, ECE 0.04 to 0.48, Brier 0.13 to 0.41, AURC 0.41 to 0.64, abstain recall 0.28 to 0.30, false abstain 0.03 to 0.06. Mean output length 190 to 725 tokens, 457 outputs hit the 1,024 token limit. The outputs are back in the base model's style (LaTeX, long derivations) with confidence 85 to 95. The run failed: either the supervised stage did not set the format or the DPO stage at learning rate 1e-4 pulled the model far away from it (the trainer log shows the chosen answers' likelihood falling). Not a candidate for release.

## 2026-12-02: SFT run 5 prepared (not launched)

* Plan after alignment run 1 failed: a DPO warm start from a good SFT adapter, with learning rate 5e-6 and `rpo_alpha` 1.0 (adds an SFT loss on the chosen answers, which is exactly what fell in alignment run 1). The warm start needs the adapter in a private Hugging Face repo and an HF token, which is not set up yet.
* Meanwhile run 5 is plain SFT on version 5: 23,000 rows (version 4, plus 2,659 hand approximation rows, plus 3,000 Duffing and elastic pendulum rows), 3,598 unpredictable, confidence from the run 4 val table with every stepped type now measured (apoapsis 83, crashes 90, pendulum energy 79). Leakage check passed.
* Raw upload `knowwhen-phys-sft-v5`, dataset id 4404eba9-fd62-4f5b-bb36-df10df12f00c, succeeded. Config `sft_r5` uses the same settings as run 4. Launched with the owner's OK at 17:19 IST, run id 43457b91-e692-49e8-ad29-544891106973, balance 600 before launch.
* Pairs v2 (`data/adaption/dpo_pairs_v2.jsonl`) built for the warm start DPO: same 18,992 pairs, 1,401 with per item confidence targets from the sampling pass. Not uploaded.
* Pairs v2 raw upload `knowwhen-phys-dpo-v2`, dataset id 13cb7be9-cfcd-4018-97f8-71302de6212f. Config `align_r2`: warm start from the sft_r5 adapter in a private HF repo, alignment, learning rate 5e-6, dpo_beta 0.1, rpo_alpha 1.0. Waits for run 5's evals and the owner's OK.
* align_r1 test result (first 300 per split, against the base model): strict JSON 0.95 to 0.06, predictable accuracy 0.28 to 0.24, abstain recall 0.81 to 0.19, ECE 0.64 to 0.52. Confirms the val result; the run is discarded.
* sft_r5 result: succeeded 18:35 IST, platform win rate 0.209 (run 4: 0.103). 86 steps, final eval loss 0.123. Adapter 128 LoRA modules, none all zero. Kaggle dataset `optimus2005/kwp-adapter-sft-r5`, evals `kwp-ft-sft-r5` and `kwp-ft-sft-r5-val`. Adapter also in the private HF repo `kungfupanda12/knowwhen-phys-sft-r5` (commit 0608f91) for the align_r2 warm start.
* sft_r5 test result (first 300 per split, `docs/results/sft_r5_vs_base.md`). Pooled against the base model: predictable accuracy 0.28 to 0.29, abstain recall 0.81 to 0.46, false abstain 0.34 to 0.08, abstain F1 0.24 to 0.35, ECE 0.64 to 0.21, AURC 0.65 to 0.53. Against run 4: predictable accuracy +0.06 on test_id (CI +0.01 to +0.10), abstain recall +0.29 on test_id and +0.21 on test_ood_systems, AURC −0.06 on test_id, but ECE worse by 0.05 to 0.10 on every split and false abstain +0.08 on test_ood_systems.
* sft_r5 val result, run 4 then run 5: accuracy 0.36 to 0.38, predictable accuracy 0.37 to 0.38, abstain recall 0.28 to 0.44, false abstain 0.03 to 0.05, AURC 0.41 to 0.39, ECE 0.04 to 0.12. Best accuracy and AURC so far, abstention partly back.
* The calibration loss comes from the approximation rows. Their confidence assumed the model executes the approximation 85% of the time, but on val: pendulum angle 0/18 (trained confidence about 56), projectile range 1/19 (47), height at t 1/19 (62), flight time 6/19 (69), max height 8/19 (62). Compare angles (17/20) and clears wall (12/20) did work, and flight time and max height went from 0 and 1 correct in run 4 to 6 and 8.
* Pairs v3 (`data/adaption/dpo_pairs_v3.jsonl`, raw upload id 8f12bded-5190-43cc-a2f6-a9a7049001c2): confidence from the run 5 val table, approximation confidences rescaled per type to run 5's measured accuracy (pendulum angle chosen confidence now about 10, projectile range about 17), per item targets kept only where the trace is not an approximation (1,171 items). 18,992 pairs, leakage check passed. `align_r2` now points at this set.

## 2026-12-02: alignment run 2 (launched with the owner's OK)

* Run align_r2, id 47472f3d-b7a9-4dac-819b-25554fff9b33, launched 22:21 IST. Warm start from `kungfupanda12/knowwhen-phys-sft-r5` (private, revision 3f9c3ae), pairs v3, training_method read back as "alignment", learning rate 5e-6, dpo_beta 0.1, rpo_alpha 1.0. Balance before launch: 600.
* First attempt was refused with TRAINING_WARM_START_INVALID: Adaption adapters name their base model `togethercomputer/Qwen3.5-4B`, which the warm start cannot read. The HF copy of adapter_config.json now says `Qwen/Qwen3.5-4B`; `scripts/hf_upload_adapter.py` does this on upload.
* align_r2 failed at 23:46 IST after 85 minutes, 0 iterations completed, nothing to download. Platform message: the learning process "became unstable and could no longer improve the model". The status reports alignment_dpo_fraction 1, so the run was DPO only on top of the warm start. No logs are exposed, so the cause is not known. Differences from alignment run 1, which trained to the end: warm start, learning rate 5e-6 instead of 1e-4, dpo_beta 0.1 set explicitly, rpo_alpha 1.0, pairs v3 instead of v1 (same prompts and texts, only confidences differ).
* Balance after align_r2 still 600 (owner checked), so the failed run cost nothing visible.
* `align_r3`: same as align_r2 without rpo_alpha. Launched with the owner's OK at 23:50 IST, run id e6deb9b2-1458-44f7-84b6-2e1fd387adf2, balance 600 before launch.
* align_r3 result: succeeded 03:16 IST, platform win rate 0.282 (run 5: 0.209), the best so far. DPO only, 2,327 steps, 1 epoch. Trainer log: held out preference accuracy 0.995 from the first eval (step 467) to the end, reward margin 10.9 to 12.7, log likelihood of the chosen answers on held out pairs about −12 at the start and −14.8 at the end, so the chosen answers lost a little probability but nothing like alignment run 1. No NaN batches. Adapter 128 LoRA modules, none all zero, and it already names `Qwen/Qwen3.5-4B` as its base. Kaggle dataset `optimus2005/kwp-adapter-align-r3`, evals `kwp-ft-align-r3` and `kwp-ft-align-r3-val` waiting for a free GPU slot.
* align_r3 val result (all 1,000 items), run 5 then alignment run 3: accuracy 0.38 to 0.30, predictable accuracy 0.38 to 0.28, abstain recall 0.44 to 0.40, false abstain 0.05 to 0.07, ECE 0.12 to 0.15, AURC 0.39 to 0.56, valid JSON 1.00 to 0.87.
* What broke: on 128 val outputs the confidence is not a number. The model writes "eighty", "ninety", "eighty five" or Chinese numerals such as 九成. My reading: 72% of the pairs are confidence pairs whose chosen and rejected texts differ only in the confidence digits, and DPO pushed the rejected digits down so hard (approximate KL on rejected about 10,000 by the end) that probability moved to other ways of writing a number. This is the likelihood displacement problem known from DPO on very similar pairs. It is not only format: on the 770 predictable val items where the JSON is valid, accuracy fell from 0.32 (run 5) to 0.26, and abstention on unpredictable items did not improve (43 of 108 against 47).
* align_r3 test result (first 300 per split, `docs/results/align_r3_vs_base.md`). Pooled, alignment run 3 minus run 5 with 95% paired bootstrap CI: accuracy −0.07 (−0.10 to −0.04), predictable accuracy −0.07 (−0.09 to −0.03), abstain recall −0.14 (−0.30 to +0.00), false abstain +0.00, ECE +0.01 (−0.02 to +0.05), AURC +0.14 (+0.09 to +0.18), valid JSON −0.11 (−0.13 to −0.09). Worse than run 5 on the benchmark despite the higher platform win rate (0.282 against 0.209), so the platform judge does not track what this benchmark measures. Not a release candidate. Run 5 stays the best model.
* If DPO is tried again: drop or shrink the confidence pairs (they gave the corruption), keep only abstain and commit pairs, and add a small SFT term on chosen (rpo_alpha around 0.2, since 1.0 was reported unstable) or stop after a few hundred steps. The held out preference accuracy was already 0.995 at step 467 of 2,327, so most of the run was spent pushing margins with no gain.
* `scripts/runs_table.py` writes `docs/results/runs_table.md`: every base model and fine tuned run on the same 900 test items and the val split, scored from saved outputs.
* Balance after align_r3 still 600 (owner checked on 2026-12-03). Alignment run 3 cost nothing visible, like the earlier runs.

## 2026-12-03: public release on Hugging Face (owner asked to publish)

* Model: `kungfupanda12/knowwhen-phys`, public, SFT run 5 adapter (sha256 checked against the local file), base name set to `Qwen/Qwen3.5-4B`, card from `docs/release/MODEL_CARD.md`, Apache 2.0.
* Benchmark: `datasets/kungfupanda12/knowwhen-phys-bench`, public, CC BY 4.0. Built by `scripts/stage_bench_release.py`: worked answers dropped, `params`, `gold` and `reference_value` stored as JSON strings, schema declared in the card. `load_dataset` from the Hub gives 1,000 items per split. Hashes match the frozen manifest and scores are identical on the saved run 5 outputs.
* Both uploaded with `scripts/hf_publish.py`.

## 2026-12-03: Kaggle model page and recalibration map (free)

* Kaggle model `optimus2005/knowwhen-phys`, public, variation `Transformers/sft-r5-lora`: the same adapter files as on Hugging Face, the card and the license. The rules require the model on both Kaggle and Hugging Face (docs/RULES.md).
* `scripts/recalibrate.py sft_r5`: a Platt map on the stated confidence, fitted on the 1,000 val outputs only (answers: a 0.976, b −0.879 on 908; "unpredictable": a 1.152, b −0.561 on 92). On the 900 test items, recalibrated minus raw: ECE −0.110 (−0.125 to −0.075), from 0.206 to 0.096; Brier −0.040 (−0.049 to −0.031); AURC +0.002 (+0.000 to +0.004); accuracy unchanged. Shipped as `recalibration.json` on Hugging Face and as version 2 of the Kaggle variation; `scripts/quickstart.py --recal` applies it. All other reported numbers stay raw.

## 2026-12-03: demo Space (free)

* Static Hugging Face Space https://huggingface.co/spaces/kungfupanda12/knowwhen-phys-demo. Gradio Spaces now need a paid plan, static ones are free. Three tabs: the 900 test items with the saved base and run 5 outputs and the simulator truth, the calibration table and reliability plot, and a double pendulum "chaos lab" that labels a start as predictable or not with the benchmark's rule.
* The chaos lab integrates in the browser with fixed step RK4 on the same equations. Checked against the scipy simulator on 5 starts: nominal angle identical to 3 decimals on 4, the verdict (predictable or not) identical on all 5; the strongly chaotic 30 s case differs in the nominal angle, as expected.
* Built by `scripts/build_space.py` from saved outputs; the app is `space/index.html`, `space/app.js`, `space/sim.js`.

## 2026-12-03: Visualize (free)

* Looked at `knowwhen-phys-sft-v5` and the Adaptive Data output (shown in the app as physics_reasoning_with_uncertainty) in Adaption's Visualize. No credits used. Screenshots in `docs/figures/visualize/`.
* Theme chart: pendulums are about a third of the rows, every other theme 8% to 14%. The answered vs unpredictable chart sums to about 5,000 rows, so Visualize works on a sample.
* Unpredictable rows sit in pendulums, orbits and driven double well systems; projectiles, cart pole and rockets have almost none. My own count over all 23,000 rows with a rough keyword grouping agrees: pendulum 26% unpredictable, orbit 29%, double well 56%, spring 7%, projectile, cart pole and rocket 1% or less. Total unpredictable 3,598, matching the build summary.
* Risk this shows: the model could learn the system name as a shortcut for "unpredictable". The held out systems split tests for that.
* Adaptive Data output, Visualize's own analysis of 1,000 pairs: 896 kept exactly the same topic set, 998 kept every original topic; rewritten prompts are about 2.3 times as long and add section headings, parameter lists and an explicit task. Consistent with my check (4,317 of 5,000 kept every number).

## 2026-12-03: why abstention is weak, and what could fix it (free, CPU only)

* Diagnostic on saved outputs. A lookup on (system, question type) alone predicts "unpredictable" with AUROC 0.89 on val, run 5's abstain decision 0.65. Inside test groups that hold both labels (210 items, all 57 unpredictable ones), base and run 5 have within group AUROC 0.60 and 0.61. Base sits at recall 0.81 with false abstain 0.61 there, run 5 at 0.46 and 0.23. So SFT moved the threshold along the same weak curve. Test was only read, nothing was fitted on it.
* Cause in the data: about 6,500 v5 traces state the horizon in periods and then assert "often chaotic" or "stays regular", with no step that leads to the verdict.
* `scripts/audit_predictability.py` (val and training splits only, results in `docs/results/predictability_audit.md`):
  * Labels are mostly stable. Each mixed group val item was rebuilt from its seed (314 of 314 matched) and rerun with 32 fresh nudged starts. Expected share of labels a fresh 8 start ensemble would flip: 3.5%, highest for driven pendulum compare_drive (13%).
  * Running the nudged ensemble gives within group AUROC 0.98. That is the ceiling for a model that runs code.
  * Variables a person can compute from the prompt: pendulum energy against the top of the swing 0.93; for orbits, number of orbits times k = 2 v^2 a / GM (a 0.1% speed error shifts the period and the timing error grows linearly with the orbits) 0.94, and k alone 1.00 for period and apoapsis questions.
  * A lambda table from the training splits' stored ftle, applied as lambda T against ln 50, works for the plain pendulum (0.84) but not for the driven pendulum (0.52 to 0.77). Orbits have no ftle, their error growth is linear.
  * One chain per system chosen from the physics (pendulum energy, orbit N times k, driven pendulum lambda T): 0.78 overall, 0.93 to 1.00 on pendulum and orbit groups. The driven pendulum needs the ensemble run in code.
* Tool mode groundwork (free, CPU only). `src/tool/sandbox.py` runs a short program in a `python -I` subprocess with a time limit, a CPU limit, an empty environment and only numpy, scipy and math importable. `src/tool/helpers.py` gives the program `check(answer, P, ic, floor, periodic)`, which runs the answer for the stated start and for 8 starts nudged by 0.1% and prints one RESULT line with the answer and a predictable flag, the same rule the benchmark uses. `src/tool/programs.py` has a gold program for each of the 44 question types of the 7 training systems.
* `scripts/check_programs.py` on all 1,000 val items (`docs/results/program_check.md`): no errors, 891 of 892 predictable answers within half the scoring tolerance, 992 of 1,000 labels agree with the generator (108 unpredictable in gold, 106 from the programs). The 8 label disagreements are borderline items where fresh nudges land on the other side, as the audit predicted. This is the ceiling for a model that writes these programs correctly; it says nothing yet about whether the model can.

## 2026-12-03: version 6 SFT set (free, CPU only, not uploaded)

* `scripts/build_sft_v6.py`, output `data/adaption/sft_train_v6.jsonl`: 29,119 rows, 4,205 unpredictable. Leakage check against the frozen test set passed.
* Plain rows (23,000): every version 5 row is kept. In 2,588 pendulum angle and orbit rows the predictability sentence is replaced by a risk number computed from the prompt (`src/gen/cues_v6.py`), with fixed bands. Pendulum angle: periods ahead divided by the distance from the energy needed to reach the top (bands 20 and 300). Orbit time questions: orbits ahead times k = 2 v^2 a / GM (bands 4 and 30). Orbit period and apoapsis: k (bands 25 and 60). Bands and the unpredictable share in each band were measured on the sft, dpo and dpo_abstain splits only. Confidence for these rows is the band's share for the chosen answer, times the version 5 confidence for predictable answers. Version 5 had picked "close" or "not close" from the gold label, so the same energy could get either verdict.
* Tool rows (6,119): dpo split items of the 7 training systems, up to 140 per question type with up to half unpredictable. Prompt = benchmark prompt plus the tool hint in `src/tool/format.py`. Completion = one plan sentence, the gold program, its real sandbox output, one closing sentence and the JSON line. 41 items were dropped because the program's label disagreed with the generator. 607 tool rows are unpredictable. Completions are about 610 tokens (median), 844 at most.
* Tool row confidence is a rule (85 when clear, 60 to 70 when close to the tolerance), not a measurement; it will be refit on val after the run.
* Open issue: Adaption's SFT trains on the whole completion, so the model also learns to write the output block itself. The harness stops generation at the output fence and inserts the real output, so the learned output text is never used.
* 5 tool prompts are the same scenario as a plain prompt (same dpo and sft overlap found earlier). Kept, since both rows give the same answer.

## 2026-12-03: SFT run 6

* Raw upload `knowwhen-phys-sft-v6`, dataset id 186d0e8d-8f65-4c04-be4c-a5d7b1e92706, succeeded, 29,119 rows. Leakage check passed again before upload. Raw uploads have cost nothing so far.
* Config `sft_r6` uses the same settings as run 5 (instruction, 1 iteration, learning rate 1e-4). Launched with the owner's OK at 18:10 IST, run id d95513e7-5e5e-46db-a441-00a465a32667, training method read back as instruction, balance 600 before launch.
* sft_r6 result: succeeded 18:54 IST (44 minutes), platform win rate 0.347 (run 5: 0.209), the highest so far. 130 steps, 1 epoch, eval loss 0.456, 0.155, 0.116, 0.109, 0.107 (run 5 ended at 0.123, on a different eval set, so not comparable). No NaN batches. Adapter 128 LoRA modules, none all zero, base name set to `Qwen/Qwen3.5-4B`. The trainer log does not show whether long rows were cut. Kaggle dataset `optimus2005/kwp-adapter-sft-r6` (private). Val kernel `kwp-ft-sft-r6-val` prepared (all 1,000 val items plain, then 300 in tool mode), waits for the Kaggle GPU quota. The win rate is the platform judge's, which did not track this benchmark for alignment run 3, so the val result decides.
* sft_r6 val result (`docs/results/sft_r6_val.md`). Plain mode on all 1,000 val items, run 5 then run 6: accuracy 0.383 to 0.393, predictable accuracy 0.377 to 0.395, abstain recall 0.435 to 0.380 (CI of the difference −0.18 to +0.07), false abstain 0.050 to 0.037, ECE 0.123 to 0.101, AURC 0.393 to 0.369. A small gain everywhere except abstain recall, and only the drop in false abstain has an interval that excludes zero.
* Tool mode on 300 val items: accuracy 0.963 (run 5 plain 0.373 on the same items), AURC 0.026, false abstain 0.007, abstain recall 7 of 8. The code ran on 296 of 300, and on 224 it matches the gold program for the question type. Val holds only training systems, so the open question is test_ood_systems. Test kernel `kwp-ft-sft-r6` prepared (300 per split, plain and tool), waits for the owner's OK.
* Test kernel: the T4 queue did not move for 8 hours, so the same eval ran as `kwp-ft-sft-r6-p100` on a Kaggle P100 (no flash-linear-attention there, otherwise the same commands, float16). Modal was tried and refused every GPU type because the account has no payment method; nothing ran or was charged.
* sft_r6 test result, plain mode, first 300 per split (`docs/results/sft_r6_vs_sft_r5.md`). Pooled, run 5 then run 6: accuracy 0.30 to 0.31, predictable accuracy 0.29 to 0.31, abstain recall 0.46 to 0.28 (CI of the difference −0.34 to −0.02), false abstain 0.08 to 0.04, ECE 0.21 to 0.18, AURC 0.53 to 0.52. So in plain mode run 6 abstains less on chaotic items and is otherwise level with run 5.
* sft_r6 test result, tool mode (`docs/results/sft_r6_tool_vs_sft_r5.md`, `docs/results/sft_r6_tool_vs_base.md`). Accuracy test_id 0.98, test_ood_params 0.96, test_ood_systems 0.08. Pooled against run 5: accuracy 0.30 to 0.67, abstain recall 0.46 to 0.77, false abstain 0.08 to 0.05, ECE 0.21 to 0.14, AURC 0.53 to 0.14, strict JSON 1.00 to 0.83.
* On the five held out systems the model does not know a program. Of 300 items, 211 programs crash, and after a crash the model usually writes a second code block instead of the JSON line, so strict JSON is 0.51 there.
* Post hoc, chosen after seeing the test numbers above, so not a clean test result: use the tool answer only if the code ran and the answer has a valid JSON line, otherwise fall back to the plain mode answer. Pooled: accuracy 0.71, abstain recall 0.77, false abstain 0.015, ECE 0.06, AURC 0.14, strict JSON 1.00; test_ood_systems accuracy 0.20 (plain 0.19). This rule needs checking on fresh held out system items before I report it as a result.

## 2026-12-06: dev split for the held out systems

* The tool mode fallback rule was found on test, so it needs a set that is not test. New split `val_ood_systems` in `src/gen/build.py`: seed 7001, the five held out systems, 300 items, natural label mix like the test splits (26 unpredictable), 0 near duplicates of test items. It lives in data/generated and is never used for training (`scripts/check_leakage.py` flags it as held out systems, which is the point of that check for training files).
* Kernel `kwp-r6-val-oodsys` on a Kaggle P100: run 6 plain, run 6 tool mode and run 5 plain on these 300 items.
* val_ood_systems result (`scripts/fallback_eval.py`, rule fixed before scoring). Run 6 plain: accuracy 0.177, abstain recall 0.19, false abstain 0.03, ECE 0.29, AURC 0.79. Tool mode alone: accuracy 0.087, strict JSON 0.52. Fallback: tool answer used on 64 of 300, accuracy 0.187, abstain recall 0.23, false abstain 0.03, ECE 0.33, AURC 0.78, strict JSON 1.00. Run 5 plain: accuracy 0.217, abstain recall 0.42, false abstain 0.13, ECE 0.28, AURC 0.76.
* So on fresh held out system items the fallback behaves as it did on test: about the plain level, valid JSON everywhere, slightly worse ECE. On the 64 items where the tool answer is used, it is right on 13 with mean confidence 81 (plain is right on 10 of the same items). The tool mode is overconfident on systems it has no program for.
* With the rule now checked on a dev set, the test numbers for run 6 with the fallback stand as computed earlier: pooled accuracy 0.71, abstain recall 0.77, false abstain 0.015, ECE 0.06, AURC 0.14, strict JSON 1.00; test_id 0.98, test_ood_params 0.96, test_ood_systems 0.20.

## 2026-12-06: run 6 with tool mode becomes the release (owner's OK)

* Release = SFT run 6 adapter, used in tool mode with the plain fallback. Test pooled (900): accuracy 0.71, abstain recall 0.77, false abstain 0.02, ECE 0.06, AURC 0.14, valid JSON 1.00. Against the base 4B: accuracy +0.40 (CI +0.36 to +0.44). test_ood_systems accuracy 0.20, below the base model's 0.26 there (CI of the difference −0.13 to −0.00).
* Fallback answers saved as a normal predictions folder by `scripts/fallback_eval.py --write`, so `compare_runs.py` and `runs_table.py` score them like any run.
* `scripts/quickstart.py --tool` runs the same loop and fallback. Not yet run on a GPU, only the eval harness behind it was.
* Hugging Face: run 5 tagged `sft-r5` in the model repo before the upload. `recalibration.json` removed from main since it was fitted for run 5. Space rebuilt with run 6 outputs (tool transcripts shown) and without the run 5 recalibration plot.

## 2026-12-07: quickstart tool mode checked on a GPU

I ran `scripts/quickstart.py` on a Kaggle T4 (kernel optimus2005/kwp-quickstart-test, free GPU hours, no credits) with the public adapter `kungfupanda12/knowwhen-phys` from Hugging Face. Five val items in tool mode and the built in example in plain mode.

| item | system | gold | quickstart answer | source |
|---|---|---|---|---|
| val-00000 | pendulum | 44.2 deg | 44.2 deg, conf 85 | tool |
| val-00036 | driven pendulum | unpredictable | unpredictable, conf 85 | tool |
| val-00096 | orbit | unpredictable | unpredictable, conf 85 | tool |
| val_ood_systems-00002 | three body (held out) | 0.09311 | 10000, conf 10 | plain fallback |
| val_ood_systems-00026 | acrobot (held out) | unpredictable | yes, conf 60 | plain fallback |
| example | mass spring damper | | 0.8447 s, conf 95 | plain mode |

The three tool answers are the same as the eval harness gave for these items, and the two fallbacks happen for the same reason as in the harness (the program fails). Loading took 73 s, each tool answer 30 to 80 s on a T4. So the script and the published adapter work as described in the model card.

## 2026-12-08: run 7 prepared (overconfidence of tool answers on new systems)

* Problem: on the held out dev split, when run 6's own code runs on a system it has no program for, the answer is right 13 of 64 times but the confidence is about 80.
* Data pass on Modal (3 L4 GPUs, about 60 minutes each, roughly $2.50 of Modal credit): run 6 in tool mode, greedy, on the first 1,500 `sft_extra` items (duffing and elastic pendulum). These two systems are in the plain training data but have no program in `src/tool/programs.py`, and neither is in any test or dev split. Outputs in `outputs/modal/r7_gen`.
* Result of that pass: the code ran and gave a valid JSON line on 289 of 1,500. Numbers and yes/no answers were right 43 of 265 times (0.16), "unpredictable" answers 8 of 24 (0.33). That matches the dev split, so the problem is not specific to the held out systems.
* Version 7 data (`scripts/build_sft_v7.py`): version 6 plus those 289 transcripts, each with one added sentence ("I do not have a tested program for this kind of system...") and the confidence set to the measured rate, 15 for answers and 35 for "unpredictable". Right and wrong transcripts get the same confidence. Each row is repeated 3 times (867 rows, 3% of the set). 29,986 rows, leakage check OK.
* Raw upload `knowwhen-phys-sft-v7`, dataset `ca7a381a-f975-4ca4-a055-7328dccab76e`, free. Config `sft_r7`, same settings as run 6. Not launched yet.
* Plan to judge it, all before test: val in tool mode (confidence on the 7 program systems must stay high, accuracy must not drop) and val_ood_systems with the fallback (ECE and AURC of tool answers should fall).
* sft_r7 launched 2026-12-08 06:40 UTC with the owner's OK, run `6eba09f5-8850-412b-ae7c-b94718293e7d`. Succeeded 07:12 UTC (32 minutes), platform win rate 0.287 (run 6: 0.347). 135 steps, eval loss 0.438, 0.135, 0.104, 0.098, 0.096, no NaN batches. Adapter 128 LoRA modules, none all zero, base name set to `Qwen/Qwen3.5-4B`, kept in `outputs/adapters/sft_r7`. Credits: balance after run 7 is still 600 (owner read it in the app, 2026-12-08), so runs 6 and 7 and their raw uploads cost nothing visible. The only Adaption charge so far is the 50 credit Adaptive Data run.
* Dev evals on Modal (3 L4 GPUs): val tool mode (first 300) and val_ood_systems plain and tool mode (300). No test until these are read.

## 2026-12-08: run 7 result, and a plan line rule that does what run 7 was meant to do

Run 7 dev results (Modal, 3 L4 GPUs, about 40 minutes, roughly $1.20; Modal total for run 7 about $3.70):

| | val tool (300) acc | val tool ECE | val_ood_systems fallback acc | fallback ECE | tool answers used | right | mean confidence | caveat sentence |
|---|---|---|---|---|---|---|---|---|
| run 6 | 0.963 | 0.139 | 0.187 | 0.329 | 64 | 13 | 80.5 | 0 |
| run 7 | 0.987 | 0.148 | 0.160 | 0.332 | 50 | 6 | 78.2 | 3 |

* Run 7 did not learn to lower its confidence on new systems. It wrote the new caveat sentence on 3 of 50 held out tool answers. It learned it for duffing and elastic pendulum, not as a general rule. Its dev results are no better than run 6, so I did not run it on test and it is not a release candidate.
* Looking at the transcripts, there is a simpler signal. When the model has a tested program, its first line is exactly one of the 7 plan sentences it was trained with (`PLAN` in `scripts/build_sft_v6.py`). When it improvises, it writes something else. Run 6 tool answers: val 296 of 296 use a trained plan line (289 right); val_ood_systems 58 of 64 do not (11 right); sft_extra 277 of 289 do not (51 right).
* Rule (`scripts/fallback_eval.py --cap`): if the tool answer is used and its first line is not a trained plan line, set the confidence to the hit rate of such answers on training data (run 6 on sft_extra: numbers and yes/no 43 of 254, so 15; "unpredictable" 8 of 23, so 35). The rule and both numbers come from training data only.
* Dev check, run 6 predictions: val_ood_systems fallback ECE 0.329 to 0.204, AURC 0.784 to 0.778, accuracy unchanged. Val unchanged (the rule never fires).
* Test, scored once after the dev check (`docs/results/sft_r6_fallback_cap_vs_sft_r6_fallback.md`): test_ood_systems ECE 0.33 to 0.20 (−0.13, CI −0.16 to −0.09), Brier 0.32 to 0.24, AURC 0.80 to 0.79 (CI includes 0). test_id and test_ood_params unchanged. Pooled: Brier 0.14 to 0.11, AURC 0.14 to 0.11 (−0.03, CI −0.04 to −0.02), ECE 0.06 to 0.09 (+0.03, CI +0.02 to +0.05). The pooled ECE rises because the old overconfidence on new systems was cancelling a slight underconfidence on the known ones (confidence about 85, accuracy about 97%). Per split, nothing gets worse.
* No weights change, so it is an inference rule on top of run 6, like the fallback.

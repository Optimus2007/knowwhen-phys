# KnowWhen-Phys

A small model that does physics for engineering checks (robotics, aerospace) and knows when its answer should not be trusted.

KnowWhen-Phys is a LoRA adapter for Qwen3.5-4B, trained on the Adaption platform for the Adaptive Intelligence Challenge. For a question about mechanics, dynamics or control it gives:

* a short reasoning paragraph,
* a number, or yes or no,
* a confidence from 0 to 100,
* or the answer "unpredictable" when the system is chaotic or the horizon is too long for the stated measurement precision.

In tool mode the model writes a short Python program for the question, runs it from 8 starts nudged by 0.1% to see whether the answer holds, and answers from what the program printed. That is where most of the gain comes from.

I am also releasing KnowWhen-Phys-Bench, 3,000 questions with exact answers from simulators. Because every item is generated and frozen with a hash, it cannot be in any pretraining corpus.

## Links

* Model: https://huggingface.co/kungfupanda12/knowwhen-phys
* Demo: https://huggingface.co/spaces/kungfupanda12/knowwhen-phys-demo
* Model on Kaggle: https://www.kaggle.com/models/optimus2005/knowwhen-phys
* Benchmark: https://huggingface.co/datasets/kungfupanda12/knowwhen-phys-bench

## Why

Small models answer physics questions with the same confidence whether they are right or not. They also give a precise number for a double pendulum ten seconds out, which nobody can know. For an engineering check, a model that says "I am 10% sure" or "this cannot be predicted" is more useful than one that is confidently wrong.

## Results

Same 900 test items for every model (the first 300 of each test split), greedy decoding, zero shot. Lower is better for false abstain, ECE and AURC. Every number is computed from saved model outputs by `scripts/runs_table.py`.

| model | accuracy | acc. predictable | abstain recall | false abstain | ECE | AURC | valid JSON |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 0.13 | 0.14 | 0.00 | 0.01 | 0.80 | 0.86 | 0.62 |
| Qwen3.5-4B (base) | 0.31 | 0.28 | 0.81 | 0.34 | 0.64 | 0.65 | 0.95 |
| Qwen3.5-9B | 0.38 | 0.37 | 0.51 | 0.12 | 0.57 | 0.56 | 0.90 |
| 4B + SFT run 5, plain mode (previous release) | 0.30 | 0.29 | 0.46 | 0.08 | 0.21 | 0.53 | 1.00 |
| 4B + SFT run 6, plain mode | 0.31 | 0.31 | 0.28 | 0.04 | 0.18 | 0.52 | 1.00 |
| 4B + SFT run 6, tool mode with fallback, no confidence rule | 0.71 | 0.71 | 0.77 | 0.02 | 0.06 | 0.14 | 1.00 |
| **KnowWhen-Phys (4B + SFT run 6, tool mode with fallback and plan line rule)** | **0.71** | **0.71** | **0.77** | **0.02** | **0.09** | **0.11** | **1.00** |

By split, KnowWhen-Phys gets 0.98 accuracy on test_id, 0.96 on test_ood_params and 0.20 on test_ood_systems.

What changed against the base 4B model:

* Accuracy went from 0.31 to 0.71 (95% CI of the gain +0.36 to +0.44), well above Qwen3.5-9B. The model does not do the integration in its head any more. It writes the program and reads the result.
* It stopped crying wolf. The base model calls a third of the predictable questions "unpredictable" (false abstain 0.34). KnowWhen-Phys does that on 2% of them, while still catching 77% of the truly unpredictable ones.
* Its confidence means something. ECE fell from 0.64 to 0.09 and AURC from 0.65 to 0.11.
* Every answer ends in a valid JSON line.

The fallback rule (use the plain answer when the code fails or the answer has no JSON line) came from looking at the test outputs, so before reporting it I checked it on a fresh dev split of the held out systems (`val_ood_systems`, never trained on). It behaved the same way there (`docs/EXPERIMENTS.md`, 2026-12-06).

The plan line rule fixes most of the overconfidence on new systems. When the model has a tested program, its first line is exactly one of the 7 plan sentences it was trained with. When it improvises code for a system it has never seen, it writes something else, and those answers are right only about 1 time in 5. So when the first line is not a trained plan sentence, the confidence is set to 15 (35 for "unpredictable"), the hit rates of such answers measured on training data. The rule and both numbers came from training data only, I checked it on `val_ood_systems`, and only then scored it on test. On test_ood_systems it cuts ECE from 0.33 to 0.20 (95% CI of the change −0.16 to −0.09) and changes nothing on the other two splits. Pooled ECE goes up from 0.06 to 0.09, because the old overconfidence on new systems was cancelling a slight underconfidence on the known ones. Brier and AURC both improve. I also tried to teach this in training (run 7), and it did not generalise (`docs/EXPERIMENTS.md`, 2026-12-08).

Per split numbers with 95% paired bootstrap intervals are in `docs/results/sft_r6_fallback_cap_vs_base.md`, `docs/results/sft_r6_fallback_cap_vs_sft_r6_fallback.md` and `docs/results/sft_r6_fallback_vs_sft_r5.md`. All runs, including the failed ones, are in `docs/results/runs_table.md` and `docs/EXPERIMENTS.md`.

## How it was built

1. **Simulators.** 12 seeded simulators (pendulums, springs, projectiles with drag, cart pole, orbits, rockets, double pendulum, acrobot, the restricted three body problem and more), checked by physics tests, plus a Duffing oscillator and an elastic pendulum used only for extra chaotic training data.
2. **Labels from physics.** Each question is rerun from 8 starts nudged by up to 0.1%. If the answer moves past the scoring tolerance, the gold answer is "unpredictable". The label depends on the dynamics, not the system's name: a double pendulum's energy is predictable, its angle after a while is not.
3. **Adaptive Data.** I ran Adaptive Data on 5,000 training rows. Its rephrased prompts kept the scenario intact in 4,317 cases, and those went into the training set. Its rewritten answers changed numbers and confidences, so I kept the simulator answers instead (`scripts/validate_adapted.py`).
4. **Measured confidence.** The confidence in each training answer is the accuracy an earlier run actually reached on that kind of question, measured on a validation split, never on the test set.
5. **AutoScientist.** Seven SFT runs and three alignment (DPO) runs, one of which stopped as unstable. The DPO runs scored a higher platform win rate but did worse on this benchmark, so they are not released. Why is written up in `docs/EXPERIMENTS.md`.
6. **Programs instead of guesses.** After run 5 I measured that its "unpredictable" calls mostly followed the system's name, not the physics, and that its accuracy matched the base model's. So for run 6 (29,119 rows, the release) I wrote a checked program for each of the 44 question types (`src/tool/programs.py`) and added 6,119 rows where the answer is that program with the item's numbers, its real output and the conclusion. The pendulum and orbit text answers now give a risk number worked out from the question instead of a bare verdict.
7. **No leakage.** The test splits were frozen first. `scripts/check_leakage.py` checks every training set for copies, rephrased copies and near duplicate scenarios, and 5 systems are held out completely.

### Checking the data with Visualize

I looked at the run 5 training set (`knowwhen-phys-sft-v5`) in Adaption's Visualize, to check what the model was actually trained on.

![Share of prompts by theme](docs/figures/visualize/01_share_by_theme.png)
![Answered and unpredictable rows by theme](docs/figures/visualize/02_unpredictable_by_theme.png)

Two things stood out. Pendulums are the biggest theme by a wide margin. And the "unpredictable" rows are not spread evenly. They sit almost entirely in pendulums, orbits and driven double well systems, while projectiles, cart pole and rockets have almost none. That is what the physics says should happen, since those systems are not chaotic over the horizons I ask about. It also means the model could learn "pendulum means unpredictable" as a shortcut, which is why the held out systems split exists.

The bars in the second chart add up to about 5,000 rows, so Visualize seems to work on a sample. I counted the full 23,000 rows myself with a rough keyword grouping and got the same picture: about 26% of pendulum rows and 56% of double well rows are unpredictable, against 1% or less for projectiles, cart pole and rockets.

![Adaptive Data prompts before and after](docs/figures/visualize/04_adaptive_data_prompts.png)

I also used Visualize on the Adaptive Data output to compare the original and rewritten prompts. On its sample of 1,000 pairs, 896 kept exactly the same topics and 998 kept every original topic. The rewrite mostly added structure: section headings, parameter lists and an explicit task. That matches my own check, where 4,317 of 5,000 rewritten prompts kept every number.

## Output format

    <short reasoning paragraph>
    {"answer": <number|"yes"|"no"|"unpredictable">, "units": "...", "confidence": 0-100}

## Use it

    python scripts/quickstart.py --adapter kungfupanda12/knowwhen-phys --tool

It needs a GPU with about 10 GB. Without `--tool` the model answers in plain text. Keep the precision sentence and the format line at the end of the question, as the script does. The model's code runs in `src/tool/sandbox.py` (only math, numpy, scipy, json and cmath, no files, a CPU time limit). That guards against accidents but is not a security boundary.

## Benchmark

| split | systems | items | unpredictable |
|---|---|---|---|
| test_id | 7 train systems, parameters in range | 1,000 | 51 |
| test_ood_params | 7 train systems, parameters out of range | 1,000 | 52 |
| test_ood_systems | 5 held out systems | 1,000 | 75 |

Design and scoring are in `docs/BENCHMARK.md`. The files are in `bench/`, with SHA256 hashes in `bench/manifest.json`.

## Setup

    uv venv --python 3.12 ~/.venvs/knowwhen-phys
    uv pip install -r requirements.txt --python ~/.venvs/knowwhen-phys/bin/python
    cp .env.example .env   # then fill in your keys
    make test

## Layout

    src/sims/    simulators
    src/gen/     question and data generator
    src/eval/    scorer and benchmark harness
    src/tool/    tool mode sandbox, check() helper and the program for each question type
    scripts/     Adaption pipeline, evaluation and checks
    gpu_eval/    eval script used for all GPU runs (run on Kaggle)
    bench/       frozen test splits and manifest
    docs/        benchmark design, experiment log, results

## Limits

* The gain is on the 7 systems the model has programs for. On the 5 held out systems most of its code crashes, the fallback takes over, and accuracy is 0.20, below the base model's 0.26 there.
* When its code runs on a new system it is right only about 1 time in 5. The plan line rule lowers the confidence of those answers to 15, but it is a rule on top of the model, and the model on its own still says about 80. On held out systems ECE is 0.20, higher than the 0.15 on known ones.
* In plain mode run 6 catches fewer unpredictable questions than run 5 (0.28 against 0.46). Use tool mode.
* Questions are templated English. Real questions are messier.
* "Unpredictable" has one exact meaning here: with every initial value known to within 0.1%, the answer cannot be pinned down to within 5%.

## License

Code and adapter: Apache 2.0, like the base model. Benchmark data: CC BY 4.0.

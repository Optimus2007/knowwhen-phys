# KnowWhen-Phys

A small model that does physics for engineering checks (robotics, aerospace) and knows when its answer should not be trusted.

KnowWhen-Phys is a LoRA adapter for Qwen3.5-4B, trained on the Adaption platform for the Adaptive Intelligence Challenge. For a question about mechanics, dynamics or control it gives:

* a short reasoning paragraph,
* a number, or yes or no,
* a confidence from 0 to 100,
* or the answer "unpredictable" when the system is chaotic or the horizon is too long for the stated measurement precision.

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
| **KnowWhen-Phys (4B + SFT run 5)** | 0.30 | 0.29 | 0.46 | 0.08 | 0.21 | 0.53 | 1.00 |

What changed against the base 4B model:

* Its confidence means something now. ECE fell from 0.64 to 0.21, and AURC from 0.65 to 0.53, which is better than Qwen3.5-9B on both.
* It stopped crying wolf. The base model calls a third of the predictable questions "unpredictable" (false abstain 0.34). KnowWhen-Phys does that on 8% of them.
* Every answer ends in a valid JSON line.
* Raw accuracy is about the same. Many questions need a long numerical integration, which a 4B model cannot do in its head. The goal is that it says so through a low confidence.

An optional Platt recalibration map, fitted on the validation split only and shipped with the model, lowers test ECE further from 0.21 to 0.10 (95% CI of the drop 0.08 to 0.13) without changing accuracy (`docs/results/recal_sft_r5.md`).

Per split numbers with 95% paired bootstrap intervals are in `docs/results/sft_r5_vs_base.md`. All runs, including the failed ones, are in `docs/results/runs_table.md` and `docs/EXPERIMENTS.md`.

## How it was built

1. **Simulators.** 12 seeded simulators (pendulums, springs, projectiles with drag, cart pole, orbits, rockets, double pendulum, acrobot, the restricted three body problem and more), checked by physics tests, plus a Duffing oscillator and an elastic pendulum used only for extra chaotic training data.
2. **Labels from physics.** Each question is rerun from 8 starts nudged by up to 0.1%. If the answer moves past the scoring tolerance, the gold answer is "unpredictable". The label depends on the dynamics, not the system's name: a double pendulum's energy is predictable, its angle after a while is not.
3. **Adaptive Data.** I ran Adaptive Data on 5,000 training rows. Its rephrased prompts kept the scenario intact in 4,317 cases, and those went into the training set. Its rewritten answers changed numbers and confidences, so I kept the simulator answers instead (`scripts/validate_adapted.py`).
4. **Measured confidence.** The confidence in each training answer is the accuracy an earlier run actually reached on that kind of question, measured on a validation split, never on the test set.
5. **AutoScientist.** Five SFT runs and three alignment (DPO) runs, one of which stopped as unstable. SFT run 5 (23,000 rows, LoRA rank 16) is the release. The DPO runs scored a higher platform win rate but did worse on this benchmark, so they are not released. Why is written up in `docs/EXPERIMENTS.md`.
6. **No leakage.** The test splits were frozen first. `scripts/check_leakage.py` checks every training set for copies, rephrased copies and near duplicate scenarios, and 5 systems are held out completely.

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

    python scripts/quickstart.py --adapter kungfupanda12/knowwhen-phys

It needs a GPU with about 10 GB. Keep the precision sentence and the format line at the end of the question, as the script does.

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
    scripts/     Adaption pipeline, evaluation and checks
    kaggle/      eval kernel used for all GPU runs
    bench/       frozen test splits and manifest
    docs/        benchmark design, experiment log, results

## Limits

* Accuracy on predictable questions is still around 0.3. The model is a sanity check, not a replacement for a simulator.
* Abstain recall is 0.46: it still misses about half of the unpredictable questions.
* Questions are templated English. Real questions are messier.
* "Unpredictable" has one exact meaning here: with every initial value known to within 0.1%, the answer cannot be pinned down to within 5%.

## License

Code and adapter: Apache 2.0, like the base model. Benchmark data: CC BY 4.0.

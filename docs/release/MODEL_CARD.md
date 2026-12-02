---
# DRAFT. Not published. Fill the open items marked TODO before release.
base_model: Qwen/Qwen3.5-4B
library_name: peft
license: apache-2.0  # TODO confirm the Qwen3.5-4B license and match it
tags:
  - physics
  - calibration
  - abstention
  - lora
---

# KnowWhen-Phys (Qwen3.5-4B LoRA)

KnowWhen-Phys is a LoRA adapter for Qwen3.5-4B. I trained it on the Adaption platform for the Adaptive Intelligence Challenge. It answers mechanics, dynamics and control questions, and it tries to know when its answer should not be trusted.

For each question it gives:

* a short reasoning paragraph,
* a number, or yes or no,
* a confidence from 0 to 100,
* or the answer "unpredictable" when the system is chaotic or the horizon is too long for the stated measurement precision.

## Output format

    <short reasoning paragraph>
    {"answer": <number|"yes"|"no"|"unpredictable">, "units": "...", "confidence": 0-100}

## How to use

TODO: a short transformers + peft snippet, tested on the released repo before publishing.

Greedy decoding with up to 1,024 new tokens is what every number below was measured with.

## Training

TODO: fill in for the released run. The candidates and their measured results are in docs/results/runs_table.md.

* Base model: Qwen/Qwen3.5-4B.
* SFT data (version 5): 23,000 generated questions from 9 simulated systems (simple pendulum, damped and driven pendulum, mass spring damper, projectile with quadratic drag, cart pole, two body orbit, 1D rocket, Duffing oscillator, elastic pendulum), 3,598 of them labelled unpredictable. Every gold answer comes from a numerical simulation. Confidence targets come from the measured accuracy of an earlier run on the validation split, per system and question type.
* Preference data (if the DPO run is released): 18,992 pairs on prompts no SFT run saw. Three kinds: abstain on an unpredictable item rather than give the nominal value, commit on a predictable item rather than give up, and the same answer with a measured confidence rather than one 40 points off.
* Training was done by the Adaption AutoScientist, LoRA rank 16, alpha 32, all attention and MLP projections.
* No test item was used for training or for choosing the confidence targets. `scripts/check_leakage.py` checks every training set against the frozen test splits for copies, rephrased copies and near duplicate scenarios.

## Evaluation

Measured on KnowWhen-Phys-Bench (see the dataset card), greedy decoding, zero shot. Test numbers are the first 300 items of each of the three test splits pooled (900 items).

TODO: paste the release run's row from docs/results/runs_table.md, with the base model row for comparison.

What the metrics mean:

* accuracy: share of items answered correctly, where "unpredictable" is correct only on unpredictable items.
* acc. predictable: accuracy on the predictable items.
* abstain recall: share of unpredictable items the model called unpredictable.
* false abstain: share of predictable items the model called unpredictable.
* ECE and Brier: how far the stated confidence is from the actual hit rate.
* AURC: area under the risk and coverage curve. Lower means the confidence ranks right answers above wrong ones.

## Limits

* Raw accuracy on predictable items is still low (around 0.3 on test). Many question types need a long numerical integration, which a 4B model cannot do in its head. The model is meant to say so through a low confidence, not to replace a simulator.
* The questions are templated English. Real engineering questions are messier.
* "Unpredictable" here has one exact meaning: with every initial value known to within 0.1%, the answer cannot be pinned down within the scoring tolerance. It is not a general uncertainty label.
* The test splits hold out 5 systems, and results there are weaker than on the training systems.
* Calibration was measured on this benchmark only.

## Links

* Benchmark: TODO Hugging Face dataset link.
* Code: TODO GitHub link (the repo is private until release).

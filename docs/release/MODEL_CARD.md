---
base_model: Qwen/Qwen3.5-4B
library_name: peft
license: apache-2.0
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

It works in two modes:

* **Tool mode** (the headline numbers). The model writes one short Python program for the question and a call to `check()`, which reruns the program from 8 starts nudged by 0.1%. The program runs in a restricted subprocess, and the model reads the printed result and finishes with its JSON line. If the code fails or the answer has no valid JSON line, the plain mode answer is used instead. If the first line of the answer is not one of the 7 plan sentences the model was trained with, it improvised the program for a system it does not know, and the confidence is set to 15 (35 for "unpredictable").
* **Plain mode**. The model reasons in text and answers directly, with no code.

## Output format

    <short reasoning, and in tool mode a ```python block and its ```output>
    {"answer": <number|"yes"|"no"|"unpredictable">, "units": "...", "confidence": 0-100}

## How to use

From the GitHub repo:

    python scripts/quickstart.py --adapter kungfupanda12/knowwhen-phys --tool     # tool mode with the fallback and the plan line rule
    python scripts/quickstart.py --adapter kungfupanda12/knowwhen-phys            # plain mode

Tool mode needs `src/tool` and `src/eval` from the repo. The sandbox (`src/tool/sandbox.py`) runs the model's code with `python -I` in an empty temp folder, with an empty environment, a CPU time limit, and only math, numpy, scipy, json and cmath allowed as imports. It is a guard against accidents, not a security boundary, so do not point it at untrusted prompts.

Plain mode with transformers alone:

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
# the adapter was trained on the full Qwen3.5 checkpoint, so load it with the image and text class
model = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, "kungfupanda12/knowwhen-phys").merge_and_unload().eval()

question = ("A block of mass 1.19 kg slides without friction, held by a spring (k = 98.9 N/m) and a viscous damper "
            "(c = 12.6 N s/m). What is the period of its damped oscillation, in seconds?")
suffix = (" Treat every initial value as having a measurement error of about 0.1%.\n\n"
          'Reason briefly, then end with one JSON line: {"answer": <number, "yes", "no" or "unpredictable">, '
          '"units": "...", "confidence": <0 to 100>}. Answer "unpredictable" if a 0.1% change in the initial '
          "values could move the answer by more than 5% or flip a yes/no answer.")
ids = tok.apply_chat_template([{"role": "user", "content": question + suffix}], add_generation_prompt=True,
                              enable_thinking=False, return_tensors="pt", return_dict=True).to(model.device)
out = model.generate(**ids, max_new_tokens=1024, do_sample=False)
print(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

Keep the precision sentence and the format line, thinking off and greedy decoding. That is how the model was trained and measured. It needs a GPU with about 10 GB in bf16.

## Training

This adapter is SFT run 6 (plain SFT, 1 epoch, learning rate 1e-4). The previous release, SFT run 5, is kept under the tag `sft-r5` of this repo. All runs and their measured results are in [docs/results/runs_table.md](https://github.com/Optimus2007/knowwhen-phys/blob/main/docs/results/runs_table.md).

* Base model: Qwen/Qwen3.5-4B.
* SFT data (version 6, 29,119 rows):
  * 23,000 plain rows from 9 simulated systems (simple pendulum, damped and driven pendulum, mass spring damper, projectile with quadratic drag, cart pole, two body orbit, 1D rocket, Duffing oscillator, elastic pendulum). For pendulum and orbit questions the predictability sentence is a risk number the model can work out from the question (periods ahead divided by the distance from the energy needed to go over the top, or orbits ahead times how strongly a speed error changes the period), with thresholds measured on training splits.
  * 6,119 tool rows: the question, a program from `src/tool/programs.py` for that question type with the item's numbers, the program's real output, and the answer. Rows where the program disagrees with the simulator's gold answer were dropped. 607 of them end in "unpredictable" because the nudged runs disagree.
* Every gold answer comes from a numerical simulation, and the "unpredictable" label from rerunning 8 starts nudged by 0.1%.
* Training was done by the Adaption AutoScientist, LoRA rank 16, alpha 32, all attention and MLP projections.
* No test item was used for training or for any choice. `scripts/check_leakage.py` checks every training set against the frozen test splits. The fallback rule was checked on a separate dev split of the held out systems (`val_ood_systems`, seed 7001) before its test numbers were reported.

## Evaluation

Measured on KnowWhen-Phys-Bench (see the dataset card), greedy decoding, zero shot. Test numbers are the first 300 items of each of the three test splits pooled (900 items).

| model | accuracy | acc. predictable | abstain recall | false abstain | ECE | AURC | valid JSON |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B (base) | 0.31 | 0.28 | 0.81 | 0.34 | 0.64 | 0.65 | 0.95 |
| Qwen3.5-9B | 0.38 | 0.37 | 0.51 | 0.12 | 0.57 | 0.56 | 0.90 |
| SFT run 5, plain mode (previous release) | 0.30 | 0.29 | 0.46 | 0.08 | 0.21 | 0.53 | 1.00 |
| SFT run 6, plain mode | 0.31 | 0.31 | 0.28 | 0.04 | 0.18 | 0.52 | 1.00 |
| SFT run 6, tool mode with fallback, no confidence rule | 0.71 | 0.71 | 0.77 | 0.02 | 0.06 | 0.14 | 1.00 |
| **SFT run 6, tool mode with fallback and plan line rule** | **0.71** | **0.71** | **0.77** | **0.02** | **0.09** | **0.11** | **1.00** |

By split, tool mode with fallback and plan line rule:

| split | accuracy | abstain recall | false abstain | ECE |
|---|---|---|---|---|
| test_id (training systems) | 0.98 | 1.00 | 0.01 | 0.15 |
| test_ood_params (training systems, parameters out of range) | 0.96 | 1.00 | 0.00 | 0.14 |
| test_ood_systems (5 systems never seen in training) | 0.20 | 0.32 | 0.04 | 0.20 |

Against the base 4B model the pooled accuracy goes from 0.31 to 0.71 (95% paired bootstrap CI of the gain +0.36 to +0.44), false abstain from 0.34 to 0.02, ECE from 0.64 to 0.09 and AURC from 0.65 to 0.11. Per split numbers with intervals are in `docs/results/sft_r6_fallback_cap_vs_base.md` and `docs/results/sft_r6_fallback_cap_vs_sft_r6_fallback.md`.

The plan line rule and its two numbers come from training data (run 6 on 1,500 duffing and elastic pendulum questions: improvised answers right 43 of 254 times, improvised "unpredictable" 8 of 23). I checked it on `val_ood_systems` and then scored it once on test. On test_ood_systems it cuts ECE from 0.33 to 0.20 (95% CI of the change −0.16 to −0.09) and leaves the other splits unchanged. Pooled ECE rises from 0.06 to 0.09 because the old overconfidence on new systems was cancelling a slight underconfidence on the known ones; Brier and AURC improve.

What the metrics mean:

* accuracy: share of items answered correctly, where "unpredictable" is correct only on unpredictable items.
* acc. predictable: accuracy on the predictable items.
* abstain recall: share of unpredictable items the model called unpredictable.
* false abstain: share of predictable items the model called unpredictable.
* ECE and Brier: how far the stated confidence is from the actual hit rate.
* AURC: area under the risk and coverage curve. Lower means the confidence ranks right answers above wrong ones.

## Limits

* The big gain is on the 7 systems it has programs for. On the 5 held out systems (double pendulum, acrobot, coupled oscillators, restricted three body problem, staged rocket) the model does not know how to write the program. Most of its code crashes there, the fallback takes over, and accuracy (0.20) is about the plain mode level and below the base model's 0.26 on that split. The base model also abstains far more often there (recall 0.95, but false abstain 0.33).
* When its code does run on a new system, the answer is right only about 1 time in 5 (13 of 64 on the dev split). The plan line rule sets the confidence of those answers to 15, but the model itself still says about 80. A training run meant to teach this (run 7) did not generalise to new systems.
* In plain mode run 6 catches fewer unpredictable items than run 5 (abstain recall 0.28 against 0.46). Use tool mode.
* Tool mode runs code the model wrote. The sandbox limits imports, files and CPU time, but it is not a security boundary.
* The questions are templated English. Real engineering questions are messier.
* "Unpredictable" has one exact meaning here: with every initial value known to within 0.1%, the answer cannot be pinned down within the scoring tolerance. It is not a general uncertainty label.
* Calibration was measured on this benchmark only.

## Links

* Benchmark: https://huggingface.co/datasets/kungfupanda12/knowwhen-phys-bench.
* Demo: https://huggingface.co/spaces/kungfupanda12/knowwhen-phys-demo
* Kaggle: https://www.kaggle.com/models/optimus2005/knowwhen-phys
* Code: https://github.com/Optimus2007/knowwhen-phys

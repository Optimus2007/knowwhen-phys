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

## Output format

    <short reasoning paragraph>
    {"answer": <number|"yes"|"no"|"unpredictable">, "units": "...", "confidence": 0-100}

## How to use

`scripts/quickstart.py` in the GitHub repo does this end to end. The core of it:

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

The loading steps are the same as in the eval harness that produced every number below.

Greedy decoding with up to 1,024 new tokens is what every number below was measured with.

## Training

This adapter is SFT run 5 (plain SFT, 1 epoch, learning rate 1e-4). The other runs and their measured results are in [docs/results/runs_table.md](https://github.com/Optimus2007/knowwhen-phys/blob/main/docs/results/runs_table.md).

* Base model: Qwen/Qwen3.5-4B.
* SFT data (version 5): 23,000 generated questions from 9 simulated systems (simple pendulum, damped and driven pendulum, mass spring damper, projectile with quadratic drag, cart pole, two body orbit, 1D rocket, Duffing oscillator, elastic pendulum), 3,598 of them labelled unpredictable. Every gold answer comes from a numerical simulation. Confidence targets come from the measured accuracy of an earlier run on the validation split, per system and question type.
* Training was done by the Adaption AutoScientist, LoRA rank 16, alpha 32, all attention and MLP projections.
* No test item was used for training or for choosing the confidence targets. `scripts/check_leakage.py` checks every training set against the frozen test splits for copies, rephrased copies and near duplicate scenarios.

## Evaluation

Measured on KnowWhen-Phys-Bench (see the dataset card), greedy decoding, zero shot. Test numbers are the first 300 items of each of the three test splits pooled (900 items).

Rows from docs/results/runs_table.md in the GitHub repo:

| run | n | accuracy | acc. predictable | abstain recall | false abstain | ECE | Brier | AURC | valid JSON |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B zero shot | 900 | 0.31 | 0.28 | 0.81 | 0.34 | 0.64 | 0.62 | 0.65 | 0.95 |
| Qwen3.5-9B zero shot | 900 | 0.38 | 0.37 | 0.51 | 0.12 | 0.57 | 0.56 | 0.56 | 0.90 |
| 4B + SFT run 5, zero shot | 900 | 0.30 | 0.29 | 0.46 | 0.08 | 0.21 | 0.22 | 0.53 | 1.00 |

Against the base 4B model, run 5 cuts false abstentions from 0.34 to 0.08 and ECE from 0.64 to 0.21, keeps accuracy on predictable items about the same, and lowers AURC from 0.65 to 0.53. Its abstain recall (0.46) is lower than the base model's (0.81), but the base model calls a third of the predictable items unpredictable too, so its recall is not worth much. Per split numbers with 95% paired bootstrap intervals are in docs/results/sft_r5_vs_base.md.

## Recalibrated confidence (optional)

`recalibration.json` in this repo is a Platt map, p = sigmoid(a logit(c/100) + b), fitted on the 1,000 validation outputs only, with one map for answers and one for "unpredictable". `recalibrate()` in `scripts/quickstart.py` applies it. On the 900 test items it changes calibration like this (95% paired bootstrap CI):

| metric | raw | recalibrated | difference |
|---|---|---|---|
| ECE | 0.206 | 0.096 | -0.110 (-0.125 to -0.075) |
| Brier | 0.218 | 0.179 | -0.040 (-0.049 to -0.031) |
| AURC | 0.525 | 0.527 | +0.002 (+0.000 to +0.004) |

Accuracy does not change. The map mostly lowers the confidence on answers (80 becomes 62, 30 becomes 15), because the model is still somewhat overconfident. It cannot improve how well confidence ranks right above wrong answers (AURC). Every other number on this card is the raw model output.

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

* Benchmark: https://huggingface.co/datasets/kungfupanda12/knowwhen-phys-bench.
* Demo: https://huggingface.co/spaces/kungfupanda12/knowwhen-phys-demo
* Kaggle: https://www.kaggle.com/models/optimus2005/knowwhen-phys
* Code: https://github.com/Optimus2007/knowwhen-phys

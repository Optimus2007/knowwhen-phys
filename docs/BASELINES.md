# Baselines

These are the base Qwen3.5 models before any fine tuning, measured on KnowWhen-Phys-Bench v1.0.0. Every number here comes from `scripts/make_baselines.py` run on saved predictions. The full table with 95% bootstrap intervals is in [BASELINES_TABLE.md](BASELINES_TABLE.md).

## Setup

* Models: Qwen/Qwen3.5-0.8B, 4B and 9B, fp16, Hugging Face transformers on a Kaggle T4 x2 GPU. Greedy decoding, thinking off.
* Modes: zero shot (the benchmark prompt alone), few shot (three worked examples from the val split, never from test), and prompt only (zero shot plus a system prompt that explains chaos, sensitivity and calibration).
* Items: every run covers the first 300 items of each test split, so all runs see the same questions. Items are stratified by system. The 4B zero shot run also covers all 1000 items per split.
* Output budget: 1024 tokens. If a model has not finished by then, I append "I have to stop here. My final answer:" and let it write one JSON answer. The "forced" column shows how often that happened.
* Scoring: see `src/eval/score.py`. If the final JSON is broken, the answer and confidence are read with a regex, and "valid JSON" reports how often the JSON was clean.

## What the baselines show

![baselines](figures/baselines_dots.png)

* Accuracy on predictable questions is low: 0.08 to 0.20 for 0.8B, 0.09 to 0.33 for 4B, 0.27 to 0.43 for 9B.
* The 4B model says "unpredictable" too often. It catches most of the truly unpredictable items, but it also abstains on about a third of the predictable ones (false abstain 0.30 to 0.44). So its high abstain recall does not mean it can tell the two apart.
* The 0.8B model almost never abstains in zero shot mode. The 9B model abstains less often by mistake (0.09 to 0.14) but misses more truly unpredictable items on the in range splits.
* All models are badly overconfident. ECE is 0.53 to 0.85. In every run except 0.8B few shot, 92 to 99% of answers come with confidence 85 or higher, and only 14 to 38% of those answers are right.
* Prompting does not fix this. Few shot examples and the physics system prompt leave the 4B model's accuracy and ECE inside the zero shot intervals, except on held out systems, where the system prompt makes the model abstain more and answer worse.

![reliability](figures/baselines_reliability.png)

## Caveats

* With about 15 to 25 unpredictable items in each 300 item slice, the abstain recall intervals are wide. The 4B full split numbers (1000 items) are tighter.
* Most base model outputs hit the token budget (62 to 88% in zero shot mode). A larger budget might raise base accuracy somewhat. I kept 1024 to match how the fine tuned model will be run.

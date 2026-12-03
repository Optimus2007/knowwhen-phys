---
title: KnowWhen-Phys
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Physics answers that know when they cannot be trusted
---

# KnowWhen-Phys demo

Browse the 900 test questions with the base Qwen3.5-4B answer, the KnowWhen-Phys answer and the simulator's truth, see the calibration plots, and run the chaos lab, which labels a double pendulum question as predictable or not, live, the same way the benchmark does.

The model answers shown are saved outputs from the evaluation run (greedy, zero shot), not live generations. Model: https://huggingface.co/kungfupanda12/knowwhen-phys. Benchmark: https://huggingface.co/datasets/kungfupanda12/knowwhen-phys-bench. Code: https://github.com/Optimus2007/knowwhen-phys. `data/` is built by `scripts/build_space.py` in the code repo.

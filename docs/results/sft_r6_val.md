# SFT run 6 on val

Kaggle kernel `kwp-ft-sft-r6-val`, greedy decoding, 1,024 new tokens. Plain mode on all 1,000 val items, tool mode (`--tool`, `src/eval/tool_loop.py`) on 300 of them. Run 5 outputs are from `kwp-ft-sft-r5-val`. Brackets are 95% paired bootstrap intervals (1,000 resamples) of the difference. Scored with `src/eval/score.py`; in tool mode only the text after the output block is scored.

```

full val (n=1000, unpredictable=108)
  r5      acc 0.383  acc_pred 0.377  abst_recall 0.435  false_abst 0.050  ece 0.123  aurc 0.393  strict_json 1.000
  r6      acc 0.393  acc_pred 0.395  abst_recall 0.380  false_abst 0.037  ece 0.101  aurc 0.369  strict_json 1.000
    r6-r5 acc: +0.010 [-0.013, +0.035]
    r6-r5 acc_pred: +0.018 [-0.004, +0.040]
    r6-r5 abst_recall: -0.056 [-0.179, +0.065]
    r6-r5 false_abst: -0.013 [-0.026, -0.001]
    r6-r5 aurc: -0.024 [-0.053, +0.001]

tool subset (n=300, unpredictable=8)
  r5      acc 0.373  acc_pred 0.377  abst_recall 0.250  false_abst 0.051  ece 0.133  aurc 0.379  strict_json 1.000
  r6      acc 0.390  acc_pred 0.384  abst_recall 0.625  false_abst 0.038  ece 0.130  aurc 0.364  strict_json 1.000
  r6tool  acc 0.963  acc_pred 0.966  abst_recall 0.875  false_abst 0.007  ece 0.139  aurc 0.026  strict_json 0.990
    r6tool-r5 acc: +0.590 [+0.530, +0.647]
    r6tool-r5 acc_pred: +0.589 [+0.534, +0.643]
    r6tool-r5 abst_recall: +0.625 [+0.250, +1.000]
    r6tool-r5 false_abst: -0.045 [-0.069, -0.024]
    r6tool-r5 aurc: -0.353 [-0.426, -0.291]

tool: wrote code 300 ran ok 296 of 300
```

Notes

* Val holds only the seven training systems. In tool mode the model wrote a code block on all 300 items and the code ran without error on 296. On 224 of 300 the code is character for character the program from `src/tool/programs.py` for that item's question type, with the item's own numbers filled in. So on these systems the model has learned a library of programs and fills in the parameters.
* 11 of 300 tool answers are wrong: 5 pendulum `min_pulse_torque` (the longest program, 3 of them crash), 4 driven pendulum `compare_drive` (borderline yes or no cases), 1 orbit altitude, 1 cartpole energy.
* The 300 tool items hold only 8 unpredictable ones, so the abstain recall there is based on very few items.
* Whether this carries over to systems with no program in the training data is the open question. That is what test_ood_systems measures.

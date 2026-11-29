# KnowWhen-Phys-Bench design

This is a working draft. It will become the dataset card.

## What a question looks like

Every item is a mechanics, dynamics or control question with exact numbers. The prompt ends with the same two lines:

1. a measurement convention: the initial values are known to within 0.1%,
2. the answer format: a short reasoning paragraph, then one JSON line `{"answer": ..., "units": ..., "confidence": 0 to 100}`. The answer is a number, "yes", "no", or "unpredictable".

## How the gold answer is made

I simulate each scenario with scipy `solve_ivp` (RK45, rtol 1e-10, atol 1e-12) or a closed form where one exists (elliptic pendulum period, Kepler's equation, the spring solution, the rocket equation). Gold answers are computed from the numbers exactly as they appear in the prompt, after rounding to 3 significant figures.

## How "unpredictable" is decided

I rerun every question from 8 starting states, each nudged at random by up to 0.1% of each initial value. Values near zero get a small absolute floor instead, for example 0.001 degrees for an angle of 1 degree or less. Then:

* for a numeric answer, if any rerun lands farther from the gold value than the scoring tolerance (5%, or a small absolute floor per question type), the gold answer becomes "unpredictable",
* for a yes/no answer, if any rerun flips the answer, the gold answer becomes "unpredictable".

So "unpredictable" means exactly this: the stated measurement precision is not enough to pin down the answer. I also run a twin start nudged by 1e-8 and store a finite time Lyapunov estimate, ln(d(T)/d(0))/T, for each item. It is not used for the label, only for analysis and in the reasoning text.

This makes the label depend on the physics, not on the system's name. A double pendulum's energy is predictable (it is conserved) even when its angle is not. A cart pole with no controller is integrable, so it stays predictable even when started almost upright. A near circular orbit stays predictable for hundreds of orbits, while an eccentric one becomes unpredictable after a few dozen, because a 0.1% speed error shifts the period.

## Splits

| split | systems | parameters | items |
|---|---|---|---|
| test_id | 7 train systems | inside the training ranges | 1000 |
| test_ood_params | 7 train systems | at least one parameter outside the training ranges | 1000 |
| test_ood_systems | 5 held out systems | their own ranges | 1000 |

Train systems: simple pendulum, damped and driven pendulum, mass spring damper, projectile with quadratic drag, cart pole (Gymnasium equations), two body orbit, 1D rocket with drag and gravity falloff.

Held out systems: double pendulum, acrobot (Gymnasium book dynamics), planar circular restricted three body problem (Earth and Moon), coupled oscillators, two stage rocket.

Items are stratified by system and question type. Each item has its own seed, so any item can be rebuilt on its own.

## Freezing and leakage

The test splits were built first, before any training data, and their SHA256 hashes are in `bench/manifest.json`. `scripts/check_leakage.py` checks training data against them and fails on:

* an exact or whitespace normalised copy of a test prompt,
* a rephrased copy: a training prompt that contains every scenario number of a test prompt (common constants such as g are ignored),
* a near duplicate scenario: same system, same parameters, all within 2%,
* any held out system.

Training items that hit these rules are dropped while the training data is built.

## Known limits

* All questions are templated English with several phrasings per question type. Rephrasing with an LLM later could add variety.
* Confidence targets in the training data are heuristic priors. They are not part of the benchmark gold.
* With 0.1% precision, unpredictable items are a minority in the natural distribution (about 5 to 8% per test split). The training data is rebalanced. The test data is not.

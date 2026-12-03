# Predictability audit (val, generator data only)

Written by `scripts/audit_predictability.py`. 1000 val items, 108 unpredictable. 11 mixed (system, question type) groups with 314 items and 108 unpredictable. No test item and no model output is used.

## 1. Label stability (32 fresh nudged starts per item)

Rebuilt 314 of 314 items.

| chance a fresh 8 start ensemble gives the other label | items |
|---|---|
| 0.00 to 0.05 | 290 |
| 0.05 to 0.20 | 8 |
| 0.20 to 0.50 | 8 |
| 0.50 to 1.00 | 8 |

Expected share of flipped labels among mixed group items: 0.035. Among the unpredictable ones: 0.078.

| group | items | mean flip chance | items with flip chance >= 0.2 |
|---|---|---|---|
| driven_pendulum / angle_at_t | 35 | 0.002 | 0 |
| driven_pendulum / compare_drive | 39 | 0.134 | 9 |
| driven_pendulum / energy_at_t | 35 | 0.013 | 1 |
| driven_pendulum / omega_at_t | 39 | 0.000 | 0 |
| orbit / altitude_at_t | 27 | 0.098 | 3 |
| orbit / apoapsis_alt | 22 | 0.000 | 0 |
| orbit / escapes | 20 | 0.007 | 0 |
| orbit / period | 20 | 0.048 | 1 |
| orbit / speed_at_t | 25 | 0.005 | 0 |
| pendulum / angle_at_t | 31 | 0.042 | 2 |
| projectile / clears_wall | 21 | 0.002 | 0 |

Ceiling check: q from fresh nudges, used as a score, gives within group AUROC 0.981 (this is what running the ensemble in code could reach).

## 2. Regime variables computed from the prompt

Within group AUROC, weighted by unpredictable count. Higher means more unpredictable.

| variable | within group AUROC |
|---|---|
| E/E_top | 0.932 (higher means unpredictable) |
| N*k | 0.940 (higher means unpredictable) |
| Om/w0 | 0.694 (lower means unpredictable) |
| damping | 0.610 (lower means unpredictable) |
| drive | 0.541 (higher means unpredictable) |
| eps | 0.676 (higher means unpredictable) |
| k | 0.687 (higher means unpredictable) |
| periapsis_alt | 0.526 (lower means unpredictable) |
| periods | 0.694 (higher means unpredictable) |
| horizon T | 0.720 |

## 3. The lambda T rule

Lambda table: median stored ftle per (system, regime bin) over 39000 training split items, 27 bins with at least 20 items. Rule: unpredictable when lambda T > ln 50 = 3.91.

* Table lambda times T: within group AUROC 0.631.
* The item's own simulator ftle times T (not available to a model): 0.771.

| group | val unpredictable / items | AUROC of table lambda T |
|---|---|---|
| driven_pendulum / angle_at_t | 13 / 35 | 0.524 |
| driven_pendulum / compare_drive | 22 / 39 | 0.596 |
| driven_pendulum / energy_at_t | 13 / 35 | 0.773 |
| driven_pendulum / omega_at_t | 14 / 39 | 0.763 |
| orbit / altitude_at_t | 13 / 27 | 0.500 |
| orbit / apoapsis_alt | 3 / 22 | 0.500 |
| orbit / escapes | 1 / 20 | 0.500 |
| orbit / period | 4 / 20 | 0.500 |
| orbit / speed_at_t | 11 / 25 | 0.500 |
| pendulum / angle_at_t | 13 / 31 | 0.842 |
| projectile / clears_wall | 1 / 21 | 0.500 |

As a hard rule inside mixed groups: recall 0.41, false abstain 0.17 (75 unpredictable, 104 predictable).

## 4. One computable chain per system

Pendulum: energy against the top. Orbit: number of orbits times k = 2 v^2 a / GM, or k alone when the question has no time. Driven pendulum: table lambda times T. Chosen from the physics, not tuned on val.

Within group AUROC 0.777, against 0.981 for the nudged ensemble run in code.

| group | val unpredictable / items | AUROC |
|---|---|---|
| driven_pendulum / angle_at_t | 13 / 35 | 0.524 |
| driven_pendulum / compare_drive | 22 / 39 | 0.596 |
| driven_pendulum / energy_at_t | 13 / 35 | 0.773 |
| driven_pendulum / omega_at_t | 14 / 39 | 0.763 |
| orbit / altitude_at_t | 13 / 27 | 0.945 |
| orbit / apoapsis_alt | 3 / 22 | 1.000 |
| orbit / period | 4 / 20 | 1.000 |
| orbit / speed_at_t | 11 / 25 | 0.935 |
| pendulum / angle_at_t | 13 / 31 | 0.932 |

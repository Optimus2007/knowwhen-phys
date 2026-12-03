# Gold program check (val, 1000 items)

Written by `scripts/check_programs.py`. Answer ok: the nominal answer is within half the scoring tolerance of the generator's reference (same answer for yes/no). Label ok: the program's own 8 start nudge check agrees with the generator's predictable or unpredictable label.

| group | items | errors | answer ok (predictable items) | label ok | unpredictable: gold / program |
|---|---|---|---|---|---|
| cartpole / angle_at_t | 27 | 0 | 27 / 27 | 27 / 27 | 0 / 0 |
| cartpole / cart_x_at_t | 27 | 0 | 27 / 27 | 27 / 27 | 0 / 0 |
| cartpole / compare_controllers | 27 | 0 | 27 / 27 | 27 / 27 | 0 / 0 |
| cartpole / energy_at_t | 27 | 0 | 27 / 27 | 27 / 27 | 0 / 0 |
| cartpole / survives_controller | 27 | 0 | 27 / 27 | 27 / 27 | 0 / 0 |
| driven_pendulum / angle_at_t | 35 | 0 | 22 / 22 | 35 / 35 | 13 / 13 |
| driven_pendulum / compare_drive | 39 | 0 | 16 / 17 | 36 / 39 | 22 / 23 |
| driven_pendulum / energy_at_t | 35 | 0 | 22 / 22 | 34 / 35 | 13 / 12 |
| driven_pendulum / flips_before_t | 27 | 0 | 27 / 27 | 27 / 27 | 0 / 0 |
| driven_pendulum / omega_at_t | 39 | 0 | 25 / 25 | 39 / 39 | 14 / 14 |
| orbit / altitude_at_t | 27 | 0 | 14 / 14 | 24 / 27 | 13 / 12 |
| orbit / apoapsis_alt | 22 | 0 | 19 / 19 | 22 / 22 | 3 / 3 |
| orbit / crashes | 19 | 0 | 19 / 19 | 19 / 19 | 0 / 0 |
| orbit / escapes | 20 | 0 | 19 / 19 | 20 / 20 | 1 / 1 |
| orbit / min_dv_escape | 7 | 0 | 7 / 7 | 7 / 7 | 0 / 0 |
| orbit / period | 20 | 0 | 16 / 16 | 20 / 20 | 4 / 4 |
| orbit / speed_at_t | 25 | 0 | 14 / 14 | 25 / 25 | 11 / 11 |
| pendulum / angle_at_t | 31 | 0 | 18 / 18 | 30 / 31 | 13 / 12 |
| pendulum / energy_at_t | 23 | 0 | 23 / 23 | 23 / 23 | 0 / 0 |
| pendulum / max_height | 23 | 0 | 23 / 23 | 23 / 23 | 0 / 0 |
| pendulum / min_pulse_torque | 23 | 0 | 23 / 23 | 23 / 23 | 0 / 0 |
| pendulum / over_top | 22 | 0 | 22 / 22 | 22 / 22 | 0 / 0 |
| pendulum / period | 22 | 0 | 22 / 22 | 22 / 22 | 0 / 0 |
| projectile / clears_wall | 21 | 0 | 20 / 20 | 21 / 21 | 1 / 1 |
| projectile / compare_angles | 20 | 0 | 20 / 20 | 20 / 20 | 0 / 0 |
| projectile / flight_time | 19 | 0 | 19 / 19 | 19 / 19 | 0 / 0 |
| projectile / height_at_t | 19 | 0 | 19 / 19 | 19 / 19 | 0 / 0 |
| projectile / max_height | 19 | 0 | 19 / 19 | 19 / 19 | 0 / 0 |
| projectile / min_speed_for_range | 19 | 0 | 19 / 19 | 19 / 19 | 0 / 0 |
| projectile / range | 19 | 0 | 19 / 19 | 19 / 19 | 0 / 0 |
| rocket / burnout_alt | 17 | 0 | 17 / 17 | 17 / 17 | 0 / 0 |
| rocket / burnout_speed | 17 | 0 | 17 / 17 | 17 / 17 | 0 / 0 |
| rocket / compare_thrust | 17 | 0 | 17 / 17 | 17 / 17 | 0 / 0 |
| rocket / ideal_dv | 17 | 0 | 17 / 17 | 17 / 17 | 0 / 0 |
| rocket / max_alt | 17 | 0 | 17 / 17 | 17 / 17 | 0 / 0 |
| rocket / min_thrust | 17 | 0 | 17 / 17 | 17 / 17 | 0 / 0 |
| rocket / reaches_alt | 17 | 0 | 17 / 17 | 17 / 17 | 0 / 0 |
| rocket / speed_at_t | 16 | 0 | 16 / 16 | 16 / 16 | 0 / 0 |
| spring / compare_damping | 23 | 0 | 23 / 23 | 23 / 23 | 0 / 0 |
| spring / energy_at_t | 23 | 0 | 23 / 23 | 23 / 23 | 0 / 0 |
| spring / max_displacement | 23 | 0 | 23 / 23 | 23 / 23 | 0 / 0 |
| spring / min_stiffness | 22 | 0 | 22 / 22 | 22 / 22 | 0 / 0 |
| spring / period | 22 | 0 | 22 / 22 | 22 / 22 | 0 / 0 |
| spring / position_at_t | 22 | 0 | 22 / 22 | 22 / 22 | 0 / 0 |
| **all** | 1000 | 0 | 891 / 892 | 992 / 1000 | 108 / 106 |

First answer mismatches:

* val-00638 ('driven_pendulum', 'compare_drive'): program False, gold True

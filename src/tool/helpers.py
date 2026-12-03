import json
import math

import numpy as np
from scipy.integrate import solve_ivp  # noqa: F401  (for the program)
from scipy.special import ellipk  # noqa: F401  (for the program)

RTOL, ATOL = 1e-10, 1e-12


def wrap180(deg):
    """Wrap an angle in degrees to [-180, 180)."""
    return (deg + 180.0) % 360.0 - 180.0


def nudge(P, ic, rng):
    """Copy of P with every initial value in ic moved by up to 0.1% of max(|value|, floor)."""
    Q = dict(P)
    for k, floor in ic.items():
        Q[k] = P[k] + 1e-3 * max(abs(P[k]), floor) * rng.uniform(-1.0, 1.0)
    return Q


def check(answer, P, ic=None, floor=0.0, periodic=None, n=8, seed=0):
    """Run answer(P), then answer() on n starts nudged by 0.1%, and print one RESULT line.

    Numeric answers count as unpredictable when a nudged start lands farther than
    max(5% of the answer, floor) away. Yes/no answers count as unpredictable when any
    nudged start flips. A start that gives None (no answer) also counts as unpredictable.
    """
    nominal = answer(P)
    res = {"answer": nominal}
    if isinstance(nominal, (bool, np.bool_)):
        res["answer"] = bool(nominal)
    elif nominal is not None:
        res["answer"] = float(nominal)
    if ic and nominal is not None:
        rng = np.random.default_rng(seed)
        runs = [answer(nudge(P, ic, rng)) for _ in range(n)]
        if isinstance(nominal, (bool, np.bool_)):
            flips = sum(r is None or bool(r) != bool(nominal) for r in runs)
            res.update(flips=flips, predictable=flips == 0)
        elif any(r is None for r in runs):
            res.update(predictable=False, spread=None)
        else:
            d = np.abs(np.array(runs, dtype=float) - nominal)
            if periodic:
                d = np.abs((d + periodic / 2) % periodic - periodic / 2)
            tol = max(0.05 * abs(nominal), floor)
            res.update(spread=float(d.max()), tol=float(tol), predictable=bool(d.max() <= tol))
    elif nominal is None:
        res["predictable"] = None
    print("RESULT " + json.dumps(res))
    return res

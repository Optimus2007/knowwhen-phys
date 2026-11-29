"""Question framework: parameter sampling, the predictability ensemble and item assembly.

A question generator samples a scenario and returns a Scenario. The scenario
knows how to compute its answer for a batch of parameter sets, which lets the
same code produce the gold answer, a 1e-8 twin (for a finite time Lyapunov
estimate) and an ensemble of starts perturbed by the stated 0.1% measurement
error. If the ensemble answers spread wider than the scoring tolerance, or a
yes/no answer flips, the gold answer becomes "unpredictable".
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from src.sims.core import periodic_diff

MEAS_REL = 1e-3      # stated measurement precision of initial values (0.1%)
TWIN_REL = 1e-8      # twin perturbation for the Lyapunov estimate
N_ENS = 8            # ensemble members besides the gold run and the twin
REL_TOL = 0.05       # scoring tolerance for numeric answers

GENERATOR_VERSION = "1.0.0"

# Registries filled by the question modules.
QUESTIONS: dict[str, dict[str, Callable]] = {}
RANGES: dict[str, dict[str, tuple]] = {}
TRAIN_SYSTEMS = ["pendulum", "driven_pendulum", "spring", "projectile", "cartpole", "orbit", "rocket"]
HELDOUT_SYSTEMS = ["double_pendulum", "acrobot", "cr3bp", "coupled", "staged_rocket"]

# Names of parameters pushed out of range while building the current item.
OOD_LOG: list[str] = []


def question(system, qtype):
    def deco(fn):
        QUESTIONS.setdefault(system, {})[qtype] = fn
        return fn
    return deco


def sig(x, n=3):
    """Round to n significant figures."""
    x = float(x)
    if x == 0 or not math.isfinite(x):
        return x
    return round(x, -int(math.floor(math.log10(abs(x)))) + (n - 1))


def display(v):
    """Show whole numbers without a trailing .0 in prompts."""
    if isinstance(v, dict):
        return {k: display(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [display(x) for x in v]
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return int(v)
    return v


def fmt(x, n=3):
    """Format a number for prose, with n significant figures."""
    x = sig(x, n)
    if x == 0:
        return "0"
    ax = abs(x)
    if ax >= 1e5 or ax < 1e-3:
        return f"{x:.{n - 1}e}"
    s = f"{x:.{max(0, n - 1 - int(math.floor(math.log10(ax))))}f}"
    return s


class Sampler:
    """Samples named parameters inside the training box, or outside it for OOD.

    ranges: name -> (lo, hi, ood_lo, ood_hi, log). ood_lo/ood_hi may be None.
    In OOD mode one or two of the parameters that allow it are pushed outside
    [lo, hi] (into [ood_lo, lo) or (hi, ood_hi]); the rest stay inside.
    """

    def __init__(self, system, rng, ood):
        self.system, self.rng, self.ood = system, rng, ood
        self.ranges = RANGES[system]
        self.ood_keys: list[str] = []
        self._pending_ood: set[str] | None = None

    def plan(self, names):
        """Pick which of these names go out of range (OOD mode only)."""
        if not self.ood:
            self._pending_ood = set()
            return
        cand = [n for n in names if self.ranges[n][2] is not None or self.ranges[n][3] is not None]
        k = 1 if len(cand) < 3 or self.rng.random() < 0.6 else 2
        self._pending_ood = set(self.rng.choice(cand, size=min(k, len(cand)), replace=False).tolist())

    def __call__(self, name, n_sig=3):
        lo, hi, olo, ohi, log = self.ranges[name]
        out = self._pending_ood is not None and name in self._pending_ood
        if out:
            sides = []
            if olo is not None:
                sides.append((olo, lo))
            if ohi is not None:
                sides.append((hi, ohi))
            a, b = sides[self.rng.integers(len(sides))]
            self.ood_keys.append(name)
            OOD_LOG.append(name)
        else:
            a, b = lo, hi
        if log:
            v = math.exp(self.rng.uniform(math.log(a), math.log(b)))
        else:
            v = self.rng.uniform(a, b)
        v = sig(v, n_sig)
        if not out:
            v = min(max(v, lo), hi)
        return v


@dataclass
class Solved:
    answers: list                  # one per parameter set; float, bool or None
    init: np.ndarray | None = None  # (N, d) normalised states at t=0, for the Lyapunov estimate
    final: np.ndarray | None = None  # (N, d) normalised states at the horizon
    horizon: float | None = None


@dataclass
class Scenario:
    system: str
    qtype: str
    params: dict                    # every number shown in the prompt, as shown
    ic: dict                        # perturbable initial values: name -> absolute floor
    kind: str                       # "num" or "bool"
    units: str
    abs_floor: float                # absolute tolerance floor for numeric answers
    method: str                     # "closed_form", "numeric" or "inverse"
    solve: Callable[[list], Solved]
    prompt: Callable[[dict, np.random.Generator], str]
    explain: Callable[[dict, object, dict], str]
    char_time: float | None = None  # natural time scale, for horizon length in "cycles"
    horizon: float | None = None
    periodic: float | None = None
    extra: dict = field(default_factory=dict)
    ensemble: bool = True


def perturb(params, ic, rel, rng):
    q = dict(params)
    for k, floor in ic.items():
        scale = max(abs(params[k]), floor)
        q[k] = params[k] + rel * scale * rng.uniform(-1.0, 1.0)
    return q


def tolerance(sc: Scenario, gold):
    return max(REL_TOL * abs(gold), sc.abs_floor)


def evaluate(sc: Scenario, rng):
    """Run gold, twin and ensemble. Returns a dict with the label information."""
    sets = [sc.params]
    use_ens = sc.ensemble and len(sc.ic) > 0
    if use_ens:
        sets.append(perturb(sc.params, sc.ic, TWIN_REL, rng))
        sets += [perturb(sc.params, sc.ic, MEAS_REL, rng) for _ in range(N_ENS)]
    out = sc.solve(sets)
    gold = out.answers[0]
    if gold is None:
        return None
    info = dict(reference=gold, ftle=None, spread=0.0, sensitivity=0.0, ens_min=None, ens_max=None)
    if use_ens:
        ens = out.answers[2:]
        if out.init is not None and out.final is not None and out.horizon:
            d0 = np.linalg.norm(out.init[1] - out.init[0])
            dT = np.linalg.norm(out.final[1] - out.final[0])
            if d0 > 0 and dT > 0:
                info["ftle"] = float(np.log(dT / d0) / out.horizon)
        if sc.kind == "bool":
            flips = sum(1 for a in ens if a is None or bool(a) != bool(gold))
            info["spread"] = flips / len(ens)
            info["sensitivity"] = float(flips > 0) * 10.0
            predictable = flips == 0
        else:
            if any(a is None for a in ens):
                predictable = False
                info["sensitivity"] = 99.0
            else:
                vals = np.array(ens, dtype=float)
                if sc.periodic:
                    diffs = periodic_diff(vals, gold, sc.periodic)
                else:
                    diffs = np.abs(vals - gold)
                spread = float(np.max(diffs))
                info["spread"] = spread
                info["sensitivity"] = spread / tolerance(sc, gold)
                info["ens_min"], info["ens_max"] = float(vals.min()), float(vals.max())
                predictable = info["sensitivity"] <= 1.0
    else:
        predictable = True
    info["predictable"] = bool(predictable)
    return info

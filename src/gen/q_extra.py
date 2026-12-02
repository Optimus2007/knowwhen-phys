"""Two extra chaotic training systems, used only in the sft_extra split.

Why: the driven pendulum is the only chaotic training system, and abstention
recall on the held out chaotic systems (double pendulum, acrobot, three body)
is about 0.3 against 0.75 in distribution. The literature review found no
measured way to transfer abstention to a new kind of reason besides training on
more varied examples of it. Both systems below have chaotic and regular
parameter windows, so the label depends on the dynamics, not the system name.
Neither is one of the held out systems, and TRAIN_SYSTEMS and the frozen test
splits are unchanged.

* duffing: a driven, damped mass in a double well, x'' = -delta x' + a x - b x^3 + F cos(Om t).
* elastic_pendulum: a bob on a spring that can swing and stretch (two degrees of freedom).
"""
from __future__ import annotations

import numpy as np

from src.gen.render import finish_prompt
from src.gen.spec import RANGES, Sampler, Scenario, Solved, fmt, question, sig
from src.sims.core import integrate, wrap_deg

EXTRA_SYSTEMS = ["duffing", "elastic_pendulum"]


def pick(rng, items):
    return items[rng.integers(len(items))]


def _nominal(info, txt_pred, txt_unpred):
    return txt_pred if info["predictable"] else txt_unpred


# ----------------------------------------------------------------------------
# Duffing oscillator (double well)
# ----------------------------------------------------------------------------
RANGES["duffing"] = dict(
    a=(0.5, 4.0, None, None, True),
    b=(0.5, 4.0, None, None, True),
    q=(0.1, 0.6, None, None, False),     # damping / sqrt(a)
    f=(0.02, 0.8, None, None, True),     # drive in units of a^1.5/sqrt(b)
    r=(0.6, 1.6, None, None, False),     # drive frequency / sqrt(a)
    xs=(-1.6, 1.6, None, None, False),   # start position in units of sqrt(a/b)
    vs=(-1.0, 1.0, None, None, False),   # start velocity in units of a/sqrt(b)
    cycles=(1.0, 30.0, None, None, False),
)
DUFF_SETUP = [
    "A cart of unit mass sits in a double well: its acceleration is x'' = {a} x - {b} x^3 - {delta} x' + {F} cos({Om} t), "
    "with x in metres and t in seconds.",
    "A driven, damped particle moves in a two well potential. Its equation of motion is "
    "x'' = -{delta} x' + {a} x - {b} x^3 + {F} cos({Om} t) (SI units).",
]
DUFF_START = [
    "It starts at x = {x0} m with velocity {v0} m/s.",
    "At t = 0 the position is {x0} m and the velocity is {v0} m/s.",
]


def _duff_sample(sm, rng):
    sm.plan([])
    a, b = sm("a"), sm("b")
    q, f, r = sm("q"), sm("f"), sm("r")
    if rng.random() < 0.5:  # the classic chaotic window (delta 0.3, F 0.3 to 0.5, Om 1.2 in units a = b = 1)
        q, f, r = rng.uniform(0.2, 0.35), rng.uniform(0.25, 0.5), rng.uniform(1.0, 1.4)
    s = np.sqrt(a / b)
    Om = sig(r * np.sqrt(a))
    return dict(a=a, b=b, delta=sig(q * np.sqrt(a)), F=sig(f * a * s), Om=Om, x0=sig(sm("xs") * s), v0=sig(sm("vs") * a / np.sqrt(b)),
                t=sig(sm("cycles") * 2 * np.pi / Om))


def duffing_rhs(t, Y, p):
    x, v = Y[:, 0], Y[:, 1]
    return np.stack([v, -p["delta"] * v + p["a"] * x - p["b"] * x**3 + p["F"] * np.cos(p["Om"] * t)], axis=1)


def _duff_traj(sets):
    p0 = sets[0]
    Y0 = np.array([[s["x0"], s["v0"]] for s in sets])
    return integrate(duffing_rhs, Y0, p0["t"], dict(a=p0["a"], b=p0["b"], delta=p0["delta"], F=p0["F"], Om=p0["Om"]),
                     rtol=1e-9, atol=1e-11), Y0


def _duff_context(p):
    s = np.sqrt(p["a"] / p["b"])
    w = np.sqrt(2 * p["a"])
    return (f"The two wells sit at x = +-sqrt(a/b) = +-{fmt(s, 3)} m with a barrier at x = 0, and small oscillations in a well "
            f"have angular frequency sqrt(2a) = {fmt(w, 3)} rad/s. The drive is {fmt(p['F'] / (p['a'] * s), 3)} in units of a sqrt(a/b) "
            f"at {fmt(p['Om'] / np.sqrt(p['a']), 3)} times sqrt(a), with damping {fmt(p['delta'] / np.sqrt(p['a']), 3)} times sqrt(a). "
            f"t = {fmt(p['t'])} s is {fmt(p['t'] * p['Om'] / (2 * np.pi), 3)} drive periods. There is no closed form for this motion.")


def _duff_scenario(qtype, P, kind, units, floor, solve, qtext, tail):
    def prompt(p, r):
        return finish_prompt(pick(r, DUFF_SETUP).format(**p) + " " + pick(r, DUFF_START).format(**p) + " "
                             + pick(r, qtext).format(**p), r)

    def explain(p, gold, info):
        return _duff_context(p) + " " + tail(p, gold, info)

    return Scenario("duffing", qtype, P, dict(x0=0.05, v0=0.05), kind, units, floor, "numeric", solve, prompt, explain,
                    char_time=2 * np.pi / np.sqrt(2 * P["a"]), horizon=P["t"])


@question("duffing", "x_at_t")
def duff_x(rng, ood):
    P = _duff_sample(Sampler("duffing", rng, ood), rng)
    s = np.sqrt(P["a"] / P["b"])

    def solve(sets):
        tr, Y0 = _duff_traj(sets)
        sc = np.array([s, s * np.sqrt(P["a"])])
        return Solved([float(y[0]) for y in tr.final], Y0 / sc, tr.final / sc, P["t"])

    return _duff_scenario("x_at_t", P, "num", "m", 0.1 * s, solve,
                          ["Where is it at t = {t} s? Give x in metres.", "What is x at time {t} s, in m?"],
                          lambda p, g, i: _nominal(i, f"My estimate is x = {fmt(g, 4)} m.", ""))


@question("duffing", "right_well_at_t")
def duff_well(rng, ood):
    P = _duff_sample(Sampler("duffing", rng, ood), rng)
    s = np.sqrt(P["a"] / P["b"])

    def solve(sets):
        tr, Y0 = _duff_traj(sets)
        sc = np.array([s, s * np.sqrt(P["a"])])
        return Solved([bool(y[0] > 0) for y in tr.final], Y0 / sc, tr.final / sc, P["t"])

    return _duff_scenario("right_well_at_t", P, "bool", "", 0.0, solve,
                          ["At t = {t} s, is the particle on the right side (x > 0)? Answer yes or no.",
                           "Is x positive at time {t} s? Answer yes or no."],
                          lambda p, g, i: _nominal(i, "I expect it to be " + ("on the right side." if g else "on the left side."), ""))


# ----------------------------------------------------------------------------
# Elastic (spring) pendulum
# ----------------------------------------------------------------------------
RANGES["elastic_pendulum"] = dict(
    L0=(0.3, 2.0, None, None, True),
    m=(0.2, 3.0, None, None, True),
    ratio=(1.5, 9.0, None, None, False),   # (k/m) / (g/L_eq), resonance near 4
    th0=(5.0, 80.0, None, None, False),
    stretch=(-0.15, 0.25, None, None, False),  # initial extra stretch as a fraction of L_eq
    cycles=(1.0, 25.0, None, None, False),
)
ELP_SETUP = [
    "A bob of mass {m} kg hangs from a spring of natural length {L0} m and stiffness {k} N/m, and can both swing and stretch. "
    "Gravity is g = 9.81 m/s^2.",
    "An elastic pendulum: a {m} kg mass on a light spring (rest length {L0} m, k = {k} N/m) swinging in a vertical plane, g = 9.81 m/s^2.",
]
ELP_START = [
    "It is released from rest at {th0} degrees from the vertical with the spring {r0} m long.",
    "At t = 0 it is at rest, the spring makes {th0} degrees with the downward vertical and is {r0} m long.",
]


def _elp_sample(sm, rng):
    sm.plan([])
    L0, m = sm("L0"), sm("m")
    ratio = sm("ratio")
    if rng.random() < 0.5:  # near the 2:1 resonance, where the swing and stretch exchange energy
        ratio = rng.uniform(3.4, 4.6)
    # L_eq = L0 + m g / k and k/m = ratio g / L_eq  =>  L_eq = L0 (ratio) / (ratio - 1)
    Leq = L0 * ratio / (ratio - 1)
    k = sig(ratio * 9.81 / Leq * m)
    Leq = L0 + m * 9.81 / k
    th0 = sm("th0")
    if rng.random() < 0.4:
        th0 = sig(rng.uniform(35, 80))
    r0 = sig(Leq * (1 + sm("stretch")))
    t = sig(sm("cycles") * 2 * np.pi * np.sqrt(Leq / 9.81))
    return dict(m=m, L0=L0, k=k, th0=th0, r0=r0, t=t)


def elastic_rhs(t, Y, p):
    r, th, vr, w = Y[:, 0], Y[:, 1], Y[:, 2], Y[:, 3]
    ar = r * w * w + 9.81 * np.cos(th) - p["km"] * (r - p["L0"])
    aw = -(9.81 * np.sin(th) + 2 * vr * w) / r
    return np.stack([vr, w, ar, aw], axis=1)


def _elp_traj(sets):
    p0 = sets[0]
    Y0 = np.array([[s["r0"], np.radians(s["th0"]), 0.0, 0.0] for s in sets])
    return integrate(elastic_rhs, Y0, p0["t"], dict(km=p0["k"] / p0["m"], L0=p0["L0"]), rtol=1e-9, atol=1e-11), Y0


def _elp_context(p):
    Leq = p["L0"] + p["m"] * 9.81 / p["k"]
    wp, ws = np.sqrt(9.81 / Leq), np.sqrt(p["k"] / p["m"])
    return (f"At rest the spring is L0 + m g/k = {fmt(Leq, 4)} m long. The swing frequency is about sqrt(g/L) = {fmt(wp, 3)} rad/s "
            f"and the stretch frequency is sqrt(k/m) = {fmt(ws, 3)} rad/s, a ratio of {fmt(ws / wp, 3)}. "
            f"t = {fmt(p['t'])} s is {fmt(p['t'] * wp / (2 * np.pi), 3)} swing periods. The swing and the stretch are coupled, "
            "so there is no closed form.")


def _elp_scenario(qtype, P, kind, units, floor, solve, qtext, tail, periodic=None):
    Leq = P["L0"] + P["m"] * 9.81 / P["k"]

    def prompt(p, r):
        return finish_prompt(pick(r, ELP_SETUP).format(**p) + " " + pick(r, ELP_START).format(**p) + " "
                             + pick(r, qtext).format(**p), r)

    def explain(p, gold, info):
        return _elp_context(p) + " " + tail(p, gold, info)

    return Scenario("elastic_pendulum", qtype, P, dict(th0=1.0, r0=0.01), kind, units, floor, "numeric", solve, prompt, explain,
                    char_time=2 * np.pi * np.sqrt(Leq / 9.81), horizon=P["t"], periodic=periodic)


def _elp_scale(P):
    Leq = P["L0"] + P["m"] * 9.81 / P["k"]
    return np.array([Leq, 1.0, Leq * np.sqrt(9.81 / Leq), np.sqrt(9.81 / Leq)])


@question("elastic_pendulum", "angle_at_t")
def elp_angle(rng, ood):
    P = _elp_sample(Sampler("elastic_pendulum", rng, ood), rng)

    def solve(sets):
        tr, Y0 = _elp_traj(sets)
        sc = _elp_scale(P)
        return Solved([float(wrap_deg(np.degrees(y[1]))) for y in tr.final], Y0 / sc, tr.final / sc, P["t"])

    return _elp_scenario("angle_at_t", P, "num", "deg", 3.0, solve,
                         ["What is the angle from the downward vertical at t = {t} s, in degrees between -180 and 180?",
                          "Find the swing angle at time {t} s (degrees, wrapped to -180 to 180)."],
                         lambda p, g, i: _nominal(i, f"My estimate is {fmt(g, 4)} degrees.", ""), periodic=360.0)


@question("elastic_pendulum", "length_at_t")
def elp_length(rng, ood):
    P = _elp_sample(Sampler("elastic_pendulum", rng, ood), rng)
    Leq = P["L0"] + P["m"] * 9.81 / P["k"]

    def solve(sets):
        tr, Y0 = _elp_traj(sets)
        sc = _elp_scale(P)
        return Solved([float(y[0]) for y in tr.final], Y0 / sc, tr.final / sc, P["t"])

    return _elp_scenario("length_at_t", P, "num", "m", 0.02 * Leq, solve,
                         ["How long is the spring at t = {t} s, in metres?", "What is the spring length at time {t} s?"],
                         lambda p, g, i: _nominal(i, f"My estimate is {fmt(g, 4)} m.", ""))

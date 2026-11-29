"""Question generators for the seven training systems."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from src.gen.render import finish_prompt
from src.gen.spec import RANGES, Sampler, Scenario, Solved, fmt, question, sig
from src.sims import systems as S
from src.sims.core import crossings, integrate, wrap_deg


def pick(rng, items):
    return items[rng.integers(len(items))]


# ----------------------------------------------------------------------------
# Simple pendulum
# ----------------------------------------------------------------------------
RANGES["pendulum"] = dict(
    L=(0.2, 3.0, 0.03, 20.0, True),
    m=(0.1, 5.0, 0.01, 50.0, True),
    g=(9.81, 9.81, 1.6, 25.0, False),
    th0=(-160.0, 160.0, -179.0, 179.0, False),
    w0=(-3.0, 3.0, -10.0, 10.0, False),
    cycles=(0.2, 8.0, None, 40.0, False),
    amp=(5.0, 160.0, 1.0, 178.0, False),
    tp_frac=(0.05, 0.25, 0.01, 0.5, False),
)

PEND_SETUP = [
    "A simple pendulum has a light rod of length {L} m and a point bob{mass}. Gravity is g = {g} m/s^2.",
    "Consider a point mass{mass} on a massless rod of length {L} m, swinging freely with g = {g} m/s^2 and no friction.",
    "A frictionless pendulum of length {L} m{mass} swings under gravity g = {g} m/s^2.",
]
PEND_START = [
    "It starts at {th0} degrees from the downward vertical with angular velocity {w0} rad/s.",
    "At t = 0 the rod makes an angle of {th0} degrees with the downward vertical and the angular velocity is {w0} rad/s.",
]


def _pend_common(sm, rng, separatrix_ok=True, extra=(), p_sep=0.5):
    sm.plan(["L", "g", "th0", "w0", *extra])
    L, g, th0 = sm("L"), sm("g"), sm("th0")
    w0 = sm("w0")
    if separatrix_ok and rng.random() < p_sep:
        s = rng.uniform(0.995, 1.005) if rng.random() < 0.5 else rng.uniform(0.97, 1.03)
        val = 2 * g / L * (2 * s - 1 + np.cos(np.radians(th0)))
        lo, hi = RANGES["pendulum"]["w0"][:2]
        if val > 0 and (sm.ood or np.sqrt(val) <= hi):
            w0 = sig(np.sign(rng.uniform(-1, 1)) * np.sqrt(val), 3)
    return L, g, th0, w0


def _pend_solve_angle(t_key):
    def solve(sets):
        L, g = sets[0]["L"], sets[0]["g"]
        Y0 = np.array([[np.radians(s["th0"]), s["w0"]] for s in sets])
        t = sets[0][t_key]
        tr = integrate(S.pendulum_rhs, Y0, t, dict(g=g, L=L))
        Yf = tr.final
        scale = np.array([1.0, np.sqrt(g / L)])
        ans = [float(wrap_deg(np.degrees(y[0]))) for y in Yf]
        return Solved(ans, Y0 / scale, Yf / scale, t)
    return solve


def _pend_energy_ratio(L, g, th0, w0):
    return (1 - np.cos(np.radians(th0))) + L * w0**2 / (2 * g)


def _pend_motion_sentence(L, g, th0, w0):
    r = _pend_energy_ratio(L, g, th0, w0)
    if r > 2:
        return (f"Its energy is {fmt(r / 2)} times what it needs to reach the top (2mgL), "
                "so it goes over the top and keeps rotating.")
    return (f"Its energy is {fmt(r / 2)} of what it needs to reach the top, "
            f"so it swings back and forth with amplitude {fmt(np.degrees(np.arccos(1 - r)))} degrees.")


@question("pendulum", "angle_at_t")
def pend_angle(rng, ood):
    sm = Sampler("pendulum", rng, ood)
    L, g, th0, w0 = _pend_common(sm, rng, extra=["cycles"])
    T0 = 2 * np.pi * np.sqrt(L / g)
    t = sig(sm("cycles") * T0)
    P = dict(L=L, g=g, th0=th0, w0=w0, t=t)

    def prompt(p, r):
        a = pick(r, PEND_SETUP).format(mass="", **p) + " " + pick(r, PEND_START).format(**p)
        q = pick(r, ["What is the angle from the downward vertical at t = {t} s? Give it in degrees between -180 and 180.",
                     "Find the angle of the rod at time t = {t} s, in degrees, wrapped to the range -180 to 180."])
        return finish_prompt(a + " " + q.format(**p), r)

    def explain(p, gold, info):
        s = (f"The motion follows theta'' = -(g/L) sin(theta). The small angle period is 2 pi sqrt(L/g) = {fmt(T0)} s, "
             f"so t = {fmt(t)} s is about {fmt(t / T0, 2)} periods. " + _pend_motion_sentence(L, g, th0, w0) +
             " At this amplitude the small angle formula is not accurate, so I integrate the equation numerically.")
        if info["predictable"]:
            s += f" This gives theta = {fmt(gold, 4)} degrees."
        else:
            s += f" The nominal start gives {fmt(gold, 4)} degrees."
        return s

    return Scenario("pendulum", "angle_at_t", P, dict(th0=1.0, w0=0.05), "num", "deg", 3.0, "numeric",
                    _pend_solve_angle("t"), prompt, explain, char_time=T0, horizon=t, periodic=360.0)


@question("pendulum", "max_height")
def pend_max_height(rng, ood):
    sm = Sampler("pendulum", rng, ood)
    L, g, th0, w0 = _pend_common(sm, rng)
    P = dict(L=L, g=g, th0=th0, w0=w0)

    def solve(sets):
        return Solved([float(min(2 * s["L"], s["L"] * _pend_energy_ratio(s["L"], s["g"], s["th0"], s["w0"])))
                       for s in sets])

    def prompt(p, r):
        a = pick(r, PEND_SETUP).format(mass="", **p) + " " + pick(r, PEND_START).format(**p)
        q = pick(r, ["How high above its lowest point does the bob get, in metres?",
                     "What is the maximum height of the bob above the bottom of its swing?"])
        return finish_prompt(a + " " + q, r)

    def explain(p, gold, info):
        r = _pend_energy_ratio(L, g, th0, w0)
        s = (f"Energy is conserved. Per unit mass the energy above the lowest point is gL(1 - cos theta0) + (L w0)^2/2, "
             f"which corresponds to a height of {fmt(r * L)} m. ")
        if r * L >= 2 * L:
            s += f"That exceeds the top of the circle (2L = {fmt(2 * L)} m), so the bob goes over the top and the maximum height is 2L."
        else:
            s += "That is below the top of the circle (2L), so this is the turning height."
        return s

    return Scenario("pendulum", "max_height", P, dict(th0=1.0, w0=0.05), "num", "m", 0.01 * L, "closed_form",
                    solve, prompt, explain)


@question("pendulum", "period")
def pend_period(rng, ood):
    sm = Sampler("pendulum", rng, ood)
    sm.plan(["L", "g", "amp"])
    L, g, amp = sm("L"), sm("g"), sm("amp")
    P = dict(L=L, g=g, amp=amp)

    def solve(sets):
        return Solved([float(S.pendulum_period(s["L"], s["g"], np.radians(s["amp"]))) for s in sets])

    def prompt(p, r):
        a = pick(r, PEND_SETUP).format(mass="", **p)
        q = pick(r, ["It is released from rest at {amp} degrees from the vertical. What is the period of the oscillation in seconds?",
                     "The bob is pulled to {amp} degrees and let go from rest. How long is one full swing (the period)?"])
        return finish_prompt(a + " " + q.format(**p), r)

    def explain(p, gold, info):
        T0 = 2 * np.pi * np.sqrt(L / g)
        return (f"The small angle period is 2 pi sqrt(L/g) = {fmt(T0, 4)} s. At {fmt(amp)} degrees the exact period is "
                f"T = 4 sqrt(L/g) K(k) with k = sin(amplitude/2) = {fmt(np.sin(np.radians(amp) / 2), 4)}, which gives "
                f"{fmt(gold, 4)} s, {fmt((gold / T0 - 1) * 100, 2)}% longer than the small angle value.")

    return Scenario("pendulum", "period", P, dict(amp=1.0), "num", "s", 0.0, "closed_form", solve, prompt, explain)


@question("pendulum", "over_top")
def pend_over_top(rng, ood):
    sm = Sampler("pendulum", rng, ood)
    L, g, th0, w0 = _pend_common(sm, rng, p_sep=0.6)
    P = dict(L=L, g=g, th0=th0, w0=w0)

    def solve(sets):
        return Solved([bool(_pend_energy_ratio(s["L"], s["g"], s["th0"], s["w0"]) > 2.0) for s in sets])

    def prompt(p, r):
        a = pick(r, PEND_SETUP).format(mass="", **p) + " " + pick(r, PEND_START).format(**p)
        q = pick(r, ["Does the pendulum ever go over the top of its circle? Answer yes or no.",
                     "Will the bob pass through the top of the circle at some point? Answer yes or no."])
        return finish_prompt(a + " " + q, r)

    def explain(p, gold, info):
        r = _pend_energy_ratio(L, g, th0, w0)
        return (f"Reaching the top needs energy 2mgL above the bottom. Here E/(mgL) = (1 - cos theta0) + L w0^2/(2g) = "
                f"{fmt(r, 4)}, compared with 2. " + ("It has enough energy, so it goes over the top."
                                                      if gold else "It does not have enough energy, so it turns back."))

    return Scenario("pendulum", "over_top", P, dict(th0=1.0, w0=0.05), "bool", "", 0.0, "closed_form",
                    solve, prompt, explain)


@question("pendulum", "energy_at_t")
def pend_energy(rng, ood):
    sm = Sampler("pendulum", rng, ood)
    L, g, th0, w0 = _pend_common(sm, rng, separatrix_ok=False, extra=["m"])
    m = sm("m")
    T0 = 2 * np.pi * np.sqrt(L / g)
    t = sig(sm("cycles") * T0)
    P = dict(L=L, g=g, th0=th0, w0=w0, m=m, t=t)

    def solve(sets):
        return Solved([float(S.pendulum_energy(np.radians(s["th0"]), s["w0"], s["m"], s["L"], s["g"])) for s in sets])

    def prompt(p, r):
        a = pick(r, PEND_SETUP).format(mass=f" of mass {p['m']} kg", **p) + " " + pick(r, PEND_START).format(**p)
        q = pick(r, ["What is its total mechanical energy at t = {t} s, measured from the lowest point, in joules?",
                     "Taking the lowest point as zero potential energy, find the total energy at t = {t} s."])
        return finish_prompt(a + " " + q.format(**p), r)

    def explain(p, gold, info):
        return (f"There is no friction or driving, so mechanical energy is conserved and the time does not matter. "
                f"E = (1/2) m L^2 w0^2 + m g L (1 - cos theta0) = {fmt(0.5 * m * L**2 * w0**2, 4)} + "
                f"{fmt(m * g * L * (1 - np.cos(np.radians(th0))), 4)} = {fmt(gold, 4)} J.")

    return Scenario("pendulum", "energy_at_t", P, dict(th0=1.0, w0=0.05), "num", "J", 0.0, "closed_form",
                    solve, prompt, explain, horizon=t)


@question("pendulum", "min_pulse_torque")
def pend_min_torque(rng, ood):
    sm = Sampler("pendulum", rng, ood)
    sm.plan(["L", "g", "m", "tp_frac"])
    L, g, m = sm("L"), sm("g"), sm("m")
    T0 = 2 * np.pi * np.sqrt(L / g)
    tp = sig(sm("tp_frac") * T0)
    P = dict(L=L, g=g, m=m, tp=tp)

    def reaches_top(tau):
        a = tau / (m * L**2)
        tr = integrate(S.pendulum_rhs, [[0.0, 0.0]], tp, dict(g=g, L=L, a_const=a), rtol=1e-10, atol=1e-12)
        th = tr.at(np.linspace(0, tp, 400))[0, 0]
        th_f, w_f = tr.final[0]
        return th.max() >= np.pi or _pend_energy_ratio(L, g, np.degrees(th_f), w_f) >= 2.0

    def solve(sets):
        lo, hi = 0.0, m * g * L
        while not reaches_top(hi):
            hi *= 2
            if hi > 1e6 * m * g * L:
                return Solved([None])
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            if reaches_top(mid):
                hi = mid
            else:
                lo = mid
        return Solved([float(hi)])

    def prompt(p, r):
        a = pick(r, PEND_SETUP).format(mass=f" of mass {p['m']} kg", **p)
        q = pick(r, ["It hangs at rest at the bottom. A constant torque is applied about the pivot for {tp} s and then removed. "
                     "What is the smallest torque, in N m, that makes the pendulum reach the top of its circle?",
                     "Starting from rest at the bottom, a constant torque acts on the pendulum for the first {tp} s only. "
                     "Find the minimum torque needed for the bob to get over the top."])
        return finish_prompt(a + " " + q.format(**p), r)

    def explain(p, gold, info):
        return (f"To reach the top the pendulum needs energy 2mgL = {fmt(2 * m * g * L, 4)} J. The torque does work "
                f"tau times the angle turned during the {fmt(tp)} s pulse, and gravity pulls back as the angle grows, "
                f"so there is no simple closed form. Searching numerically for the threshold where the energy after the "
                f"pulse just reaches 2mgL gives tau = {fmt(gold, 4)} N m.")

    return Scenario("pendulum", "min_pulse_torque", P, {}, "num", "N*m", 0.0, "inverse", solve, prompt, explain,
                    ensemble=False)


# ----------------------------------------------------------------------------
# Damped and driven pendulum
# ----------------------------------------------------------------------------
RANGES["driven_pendulum"] = dict(
    L=(0.2, 3.0, 0.03, 20.0, True),
    m=(0.1, 5.0, 0.01, 50.0, True),
    g=(9.81, 9.81, 1.6, 25.0, False),
    q=(0.1, 0.8, 0.02, 2.0, False),
    f=(0.1, 1.6, None, 3.0, False),
    r=(0.4, 1.2, 0.1, 3.0, False),
    th0=(-90.0, 90.0, -180.0, 180.0, False),
    w0=(-1.0, 1.0, -4.0, 4.0, False),
    cycles=(1.0, 25.0, None, 80.0, False),
)

DRIVEN_SETUP = [
    "A pendulum with a light rod of length {L} m and a bob of mass {m} kg has linear damping theta'' = ... - {gamma} theta' "
    "(gamma = {gamma} 1/s) and is driven by a torque {tau0} cos({Om} t) N m about the pivot. Gravity is g = {g} m/s^2.",
    "A damped, driven pendulum: rod length {L} m, bob mass {m} kg, damping rate {gamma} 1/s (the angular acceleration "
    "includes -{gamma} times the angular velocity), and a driving torque of amplitude {tau0} N m at {Om} rad/s. g = {g} m/s^2.",
]
DRIVEN_START = [
    "It starts at {th0} degrees from the downward vertical with angular velocity {w0} rad/s.",
    "At t = 0 the angle is {th0} degrees (from hanging straight down) and the angular velocity is {w0} rad/s.",
]


def _driven_sample(sm, rng):
    sm.plan(["L", "g", "q", "f", "r", "th0", "w0", "cycles"])
    L, m, g = sm("L"), sm("m"), sm("g")
    w_n = np.sqrt(g / L)
    q, f, r = sm("q"), sm("f"), sm("r")
    if not sm.ood and rng.random() < 0.7:
        # the classic chaotic window of the driven pendulum
        q, f, r = rng.uniform(0.35, 0.65), rng.uniform(1.0, 1.55), rng.uniform(0.55, 0.8)
    gamma = sig(q * w_n)
    tau0 = sig(f * w_n**2 * m * L**2)
    Om = sig(r * w_n)
    th0, w0 = sm("th0"), sm("w0")
    t = sig(sm("cycles") * 2 * np.pi / Om)
    return dict(L=L, m=m, g=g, gamma=gamma, tau0=tau0, Om=Om, th0=th0, w0=w0, t=t)


def _driven_params(p, tau0=None):
    tau = p["tau0"] if tau0 is None else tau0
    return dict(g=p["g"], L=p["L"], gamma=p["gamma"], F=tau / (p["m"] * p["L"] ** 2), Om=p["Om"])


def _driven_traj(sets, tau_key="tau0"):
    p0 = sets[0]
    pp = _driven_params(p0)
    pp["F"] = np.array([s[tau_key] / (s["m"] * s["L"] ** 2) for s in sets])
    Y0 = np.array([[np.radians(s["th0"]), s["w0"]] for s in sets])
    return integrate(S.pendulum_rhs, Y0, p0["t"], pp), Y0


def _driven_context(p):
    w_n = np.sqrt(p["g"] / p["L"])
    F = p["tau0"] / (p["m"] * p["L"] ** 2)
    return (f"The equation is theta'' = -(g/L) sin(theta) - gamma theta' + (tau0/(m L^2)) cos(Omega t). "
            f"The natural frequency is sqrt(g/L) = {fmt(w_n)} rad/s and the drive strength is "
            f"{fmt(F / w_n**2, 3)} times g/L at {fmt(p['Om'] / w_n, 3)} times the natural frequency, "
            f"with damping {fmt(p['gamma'] / w_n, 3)} times the natural frequency. "
            f"t = {fmt(p['t'])} s is {fmt(p['t'] * p['Om'] / (2 * np.pi), 3)} drive periods. "
            "Strong driving near this ratio can make the motion chaotic, so I integrate numerically and check sensitivity.")


def _driven_scenario(qtype, P, kind, units, floor, solve, qtext, explain_tail, periodic=None):
    w_n = np.sqrt(P["g"] / P["L"])

    def prompt(p, r):
        a = pick(r, DRIVEN_SETUP).format(**p) + " " + pick(r, DRIVEN_START).format(**p)
        return finish_prompt(a + " " + pick(r, qtext).format(**p), r)

    def explain(p, gold, info):
        return _driven_context(p) + " " + explain_tail(p, gold, info)

    return Scenario("driven_pendulum", qtype, P, dict(th0=1.0, w0=0.05), kind, units, floor, "numeric", solve,
                    prompt, explain, char_time=2 * np.pi / w_n, horizon=P["t"], periodic=periodic)


def _nominal(info, gold, txt_pred, txt_unpred):
    return txt_pred if info["predictable"] else txt_unpred


@question("driven_pendulum", "angle_at_t")
def driven_angle(rng, ood):
    P = _driven_sample(Sampler("driven_pendulum", rng, ood), rng)

    def solve(sets):
        tr, Y0 = _driven_traj(sets)
        sc = np.array([1.0, np.sqrt(P["g"] / P["L"])])
        return Solved([float(wrap_deg(np.degrees(y[0]))) for y in tr.final], Y0 / sc, tr.final / sc, P["t"])

    return _driven_scenario("angle_at_t", P, "num", "deg", 3.0, solve,
                            ["What is the angle at t = {t} s, in degrees wrapped to -180 to 180?",
                             "Find the pendulum angle at time {t} s (degrees, between -180 and 180)."],
                            lambda p, g, i: _nominal(i, g, f"Integrating gives {fmt(g, 4)} degrees.",
                                                     f"The nominal start gives {fmt(g, 4)} degrees."), periodic=360.0)


@question("driven_pendulum", "omega_at_t")
def driven_omega(rng, ood):
    P = _driven_sample(Sampler("driven_pendulum", rng, ood), rng)
    w_n = np.sqrt(P["g"] / P["L"])

    def solve(sets):
        tr, Y0 = _driven_traj(sets)
        sc = np.array([1.0, w_n])
        return Solved([float(y[1]) for y in tr.final], Y0 / sc, tr.final / sc, P["t"])

    return _driven_scenario("omega_at_t", P, "num", "rad/s", 0.05 * w_n, solve,
                            ["What is the angular velocity at t = {t} s, in rad/s?",
                             "Find theta' at t = {t} s."],
                            lambda p, g, i: _nominal(i, g, f"Integrating gives {fmt(g, 4)} rad/s.",
                                                     f"The nominal start gives {fmt(g, 4)} rad/s."))


@question("driven_pendulum", "energy_at_t")
def driven_energy(rng, ood):
    P = _driven_sample(Sampler("driven_pendulum", rng, ood), rng)
    w_n = np.sqrt(P["g"] / P["L"])
    mgL = P["m"] * P["g"] * P["L"]

    def solve(sets):
        tr, Y0 = _driven_traj(sets)
        sc = np.array([1.0, w_n])
        E = [float(S.pendulum_energy(y[0], y[1], P["m"], P["L"], P["g"])) for y in tr.final]
        return Solved(E, Y0 / sc, tr.final / sc, P["t"])

    return _driven_scenario("energy_at_t", P, "num", "J", 0.05 * mgL, solve,
                            ["What is the pendulum's mechanical energy (kinetic plus potential, zero at the lowest point) at t = {t} s, in J?",
                             "Find the total mechanical energy of the bob at t = {t} s, taking the bottom as zero height."],
                            lambda p, g, i: ("Energy is not conserved because of damping and driving. " +
                                             _nominal(i, g, f"Integrating gives E = {fmt(g, 4)} J.",
                                                      f"The nominal start gives {fmt(g, 4)} J.")))


@question("driven_pendulum", "flips_before_t")
def driven_flips(rng, ood):
    P = _driven_sample(Sampler("driven_pendulum", rng, ood), rng)
    w_n = np.sqrt(P["g"] / P["L"])

    def solve(sets):
        tr, Y0 = _driven_traj(sets)
        th = tr.at(np.linspace(0, P["t"], 6000))[:, 0, :]
        sc = np.array([1.0, w_n])
        return Solved([bool(np.max(np.abs(x)) >= np.pi) for x in th], Y0 / sc, tr.final / sc, P["t"])

    return _driven_scenario("flips_before_t", P, "bool", "", 0.0, solve,
                            ["Does the pendulum go over the top (pass through the upward vertical) at any time before t = {t} s? Answer yes or no.",
                             "Before t = {t} s, does the bob ever swing over the top? Answer yes or no."],
                            lambda p, g, i: _nominal(i, g, "Integrating, the pendulum " + ("does" if g else "does not") +
                                                     " pass the upward vertical in that time.",
                                                     "The nominal start " + ("does" if g else "does not") + " go over the top."))


@question("driven_pendulum", "compare_drive")
def driven_compare(rng, ood):
    P = _driven_sample(Sampler("driven_pendulum", rng, ood), rng)
    tauA = P.pop("tau0")
    tauB = sig(tauA * rng.uniform(0.5, 1.5))
    P.update(tauA=tauA, tauB=tauB, tau0=tauA)
    w_n = np.sqrt(P["g"] / P["L"])

    def solve(sets):
        A = [dict(s, tau0=s["tauA"]) for s in sets]
        B = [dict(s, tau0=s["tauB"]) for s in sets]
        tr, Y0 = _driven_traj(A + B)
        th = tr.at(np.linspace(0, P["t"], 6000))[:, 0, :]
        h = (1 - np.cos(th)).max(axis=1)
        n = len(sets)
        ans = [bool(h[i] > h[n + i] + 1e-9) for i in range(n)]
        sc = np.array([1.0, w_n])
        return Solved(ans, Y0[:n] / sc, tr.final[:n] / sc, P["t"])

    def prompt(p, r):
        setup = pick(r, DRIVEN_SETUP).replace("{tau0}", "tau0").format(**p)
        a = setup + " " + pick(r, DRIVEN_START).format(**p)
        q = pick(r, ["Compare drive A with tau0 = {tauA} N m and drive B with tau0 = {tauB} N m, from the same start. "
                     "Does drive A make the bob reach a greater maximum height during the first {t} s than drive B? Answer yes or no.",
                     "Two driving amplitudes are tried: A = {tauA} N m and B = {tauB} N m, same start, same frequency. "
                     "Over the first {t} s, does A lift the bob higher than B does? Answer yes or no."])
        return finish_prompt(a + " " + q.format(**p), r)

    def explain(p, gold, info):
        s = _driven_context(dict(p, tau0=p["tauA"]))
        s += (" I integrate both drives from the same start and compare the highest point reached. " +
              _nominal(info, gold, f"Drive A {'does' if gold else 'does not'} reach higher.",
                       f"For the nominal start drive A {'does' if gold else 'does not'} reach higher."))
        return s

    return Scenario("driven_pendulum", "compare_drive", P, dict(th0=1.0, w0=0.05), "bool", "", 0.0, "numeric",
                    solve, prompt, explain, char_time=2 * np.pi / w_n, horizon=P["t"])


# ----------------------------------------------------------------------------
# Mass spring damper
# ----------------------------------------------------------------------------
RANGES["spring"] = dict(
    m=(0.1, 10.0, 0.01, 100.0, True),
    k=(1.0, 1000.0, 0.1, 1e4, True),
    zeta=(0.0, 1.5, None, 4.0, False),
    x0=(-0.5, 0.5, -3.0, 3.0, False),
    v0=(-2.0, 2.0, -20.0, 20.0, False),
    cycles=(0.1, 10.0, None, 50.0, False),
    X=(0.02, 0.5, 0.002, 3.0, True),
)

SPRING_SETUP = [
    "A mass of {m} kg is attached to a spring with stiffness {k} N/m and a damper with coefficient {c} N s/m.",
    "A block of mass {m} kg slides without friction, held by a spring (k = {k} N/m) and a viscous damper (c = {c} N s/m).",
    "Consider the system m x'' + c x' + k x = 0 with m = {m} kg, k = {k} N/m and c = {c} N s/m.",
]
SPRING_START = [
    "It starts at x = {x0} m from equilibrium with velocity {v0} m/s.",
    "At t = 0 the displacement is {x0} m and the velocity is {v0} m/s.",
]


def _spring_sample(sm, rng, zeta_max=None, extra=()):
    sm.plan(["m", "k", "zeta", "x0", "v0", *extra])
    m, k = sm("m"), sm("k")
    for _ in range(50):
        z = sm("zeta")
        if abs(z - 1) > 0.02 and (zeta_max is None or z < zeta_max):
            break
    c = sig(2 * z * np.sqrt(k * m)) if z > 0 else 0.0
    return m, k, c


def _spring_regime(m, k, c):
    wn = np.sqrt(k / m)
    z = c / (2 * np.sqrt(k * m))
    if z < 1:
        reg = (f"underdamped (zeta = {fmt(z)}), so it oscillates at the damped frequency "
               f"{fmt(wn * np.sqrt(1 - z * z))} rad/s while decaying as exp(-{fmt(z * wn)} t)")
    else:
        reg = f"overdamped (zeta = {fmt(z)}), so it returns to equilibrium without oscillating"
    return wn, z, (f"The natural frequency is sqrt(k/m) = {fmt(wn)} rad/s and the damping ratio is "
                   f"c/(2 sqrt(km)) = {fmt(z)}. The system is {reg}.")


def _decayed(m, k, c, x0, v0, t, frac=0.02):
    """True if the oscillation amplitude at t is below frac of the start (a trivial question)."""
    wn = np.sqrt(k / m)
    x, v = S.spring_xv(t, m, k, c, x0, v0)
    return float(np.hypot(x, v / wn)) < frac * float(np.hypot(x0, v0 / wn))


@question("spring", "position_at_t")
def spring_pos(rng, ood):
    sm = Sampler("spring", rng, ood)
    m, k, c = _spring_sample(sm, rng, extra=["cycles"])
    x0, v0 = sm("x0"), sm("v0")
    wn = np.sqrt(k / m)
    t = sig(sm("cycles") * 2 * np.pi / wn)
    P = dict(m=m, k=k, c=c, x0=x0, v0=v0, t=t)
    A0 = np.hypot(x0, v0 / wn)
    if _decayed(m, k, c, x0, v0, t):
        return None

    def solve(sets):
        return Solved([float(S.spring_xv(s["t"], m, k, c, s["x0"], s["v0"])[0]) for s in sets])

    def prompt(p, r):
        a = pick(r, SPRING_SETUP).format(**p) + " " + pick(r, SPRING_START).format(**p)
        q = pick(r, ["What is the displacement x at t = {t} s, in metres?", "Find x(t) at t = {t} s."])
        return finish_prompt(a + " " + q.format(**p), r)

    def explain(p, gold, info):
        _, _, s = _spring_regime(m, k, c)
        return s + f" Solving the linear equation with x(0) = {fmt(x0)} m and x'(0) = {fmt(v0)} m/s and evaluating at t = {fmt(t)} s gives x = {fmt(gold, 4)} m."

    return Scenario("spring", "position_at_t", P, dict(x0=0.01, v0=0.01), "num", "m", 0.02 * A0, "formula",
                    solve, prompt, explain, char_time=2 * np.pi / wn, horizon=t)


@question("spring", "period")
def spring_period(rng, ood):
    sm = Sampler("spring", rng, ood)
    m, k, c = _spring_sample(sm, rng, zeta_max=0.9)
    P = dict(m=m, k=k, c=c)

    def solve(sets):
        wn = np.sqrt(k / m)
        z = c / (2 * np.sqrt(k * m))
        return Solved([float(2 * np.pi / (wn * np.sqrt(1 - z * z)))])

    def prompt(p, r):
        a = pick(r, SPRING_SETUP).format(**p)
        q = pick(r, ["What is the period of its damped oscillation, in seconds?",
                     "How long does one oscillation take (the damped period)?"])
        return finish_prompt(a + " " + q, r)

    def explain(p, gold, info):
        wn, z, s = _spring_regime(m, k, c)
        return s + f" The damped period is 2 pi / (wn sqrt(1 - zeta^2)) = {fmt(gold, 4)} s."

    return Scenario("spring", "period", P, {}, "num", "s", 0.0, "closed_form", solve, prompt, explain, ensemble=False)


def _spring_maxdisp(m, k, c, x0, v0):
    wn = np.sqrt(k / m)
    ts = np.linspace(0, 1.5 * 2 * np.pi / wn, 20001)
    x, _ = S.spring_xv(ts, m, k, c, x0, v0)
    return float(np.max(np.abs(x)))


@question("spring", "max_displacement")
def spring_maxd(rng, ood):
    sm = Sampler("spring", rng, ood)
    m, k, c = _spring_sample(sm, rng)
    x0, v0 = sm("x0"), sm("v0")
    wn = np.sqrt(k / m)
    P = dict(m=m, k=k, c=c, x0=x0, v0=v0)

    def solve(sets):
        return Solved([_spring_maxdisp(m, k, c, s["x0"], s["v0"]) for s in sets])

    def prompt(p, r):
        a = pick(r, SPRING_SETUP).format(**p) + " " + pick(r, SPRING_START).format(**p)
        q = pick(r, ["What is the largest distance from equilibrium that the mass reaches, in metres?",
                     "Find the maximum of |x(t)| over all t >= 0."])
        return finish_prompt(a + " " + q, r)

    def explain(p, gold, info):
        _, _, s = _spring_regime(m, k, c)
        return s + (" The largest excursion is either the starting point or the first turning point, where the velocity is zero. "
                    f"Evaluating the solution gives {fmt(gold, 4)} m.")

    return Scenario("spring", "max_displacement", P, dict(x0=0.01, v0=0.01), "num", "m",
                    0.01 * np.hypot(x0, v0 / wn), "formula", solve, prompt, explain)


@question("spring", "energy_at_t")
def spring_energy(rng, ood):
    sm = Sampler("spring", rng, ood)
    m, k, c = _spring_sample(sm, rng, extra=["cycles"])
    x0, v0 = sm("x0"), sm("v0")
    wn = np.sqrt(k / m)
    t = sig(sm("cycles") * 2 * np.pi / wn)
    P = dict(m=m, k=k, c=c, x0=x0, v0=v0, t=t)
    E0 = 0.5 * k * x0**2 + 0.5 * m * v0**2
    if _decayed(m, k, c, x0, v0, t):
        return None

    def solve(sets):
        out = []
        for s in sets:
            x, v = S.spring_xv(s["t"], m, k, c, s["x0"], s["v0"])
            out.append(float(0.5 * k * x**2 + 0.5 * m * v**2))
        return Solved(out)

    def prompt(p, r):
        a = pick(r, SPRING_SETUP).format(**p) + " " + pick(r, SPRING_START).format(**p)
        q = pick(r, ["What is the total mechanical energy (spring plus kinetic) at t = {t} s, in joules?",
                     "Find the energy stored in the system, (1/2) k x^2 + (1/2) m v^2, at t = {t} s."])
        return finish_prompt(a + " " + q.format(**p), r)

    def explain(p, gold, info):
        _, _, s = _spring_regime(m, k, c)
        s += f" The starting energy is {fmt(E0, 4)} J."
        if c == 0:
            return s + " With no damping the energy is conserved, so it is the same at any time."
        return s + f" The damper removes energy, and evaluating x and v at t = {fmt(t)} s gives {fmt(gold, 4)} J."

    return Scenario("spring", "energy_at_t", P, dict(x0=0.01, v0=0.01), "num", "J", 0.01 * E0,
                    "closed_form" if c == 0 else "formula", solve, prompt, explain, char_time=2 * np.pi / wn, horizon=t)


def _settling_time(m, k, c, x0, v0, band=0.02):
    wn = np.sqrt(k / m)
    z = c / (2 * np.sqrt(k * m))
    A0 = np.hypot(x0, v0 / wn)
    T_end = 12.0 / (min(z, 1 / z if z > 1 else z) * wn) + 4 * 2 * np.pi / wn
    if z > 1:
        T_end = 12.0 / ((z - np.sqrt(z * z - 1)) * wn) + 1.0 / wn
    ts = np.linspace(0, T_end, 200001)
    x, _ = S.spring_xv(ts, m, k, c, x0, v0)
    out = np.where(np.abs(x) > band * A0)[0]
    return float(ts[out[-1]]) if len(out) else 0.0


@question("spring", "compare_damping")
def spring_compare(rng, ood):
    sm = Sampler("spring", rng, ood)
    sm.plan(["m", "k", "x0", "v0"])
    m, k = sm("m"), sm("k")
    zA, zB = rng.uniform(0.05, 2.0, size=2)
    cA, cB = sig(2 * zA * np.sqrt(k * m)), sig(2 * zB * np.sqrt(k * m))
    x0, v0 = sm("x0"), sm("v0")
    P = dict(m=m, k=k, cA=cA, cB=cB, x0=x0, v0=v0)
    wn = np.sqrt(k / m)

    def solve(sets):
        return Solved([bool(_settling_time(m, k, cA, s["x0"], s["v0"]) < _settling_time(m, k, cB, s["x0"], s["v0"]))
                       for s in sets])

    def prompt(p, r):
        a = (f"A mass of {p['m']} kg on a spring with k = {p['k']} N/m starts at x = {p['x0']} m with velocity {p['v0']} m/s. "
             f"Two dampers are available: A with c = {p['cA']} N s/m and B with c = {p['cB']} N s/m.")
        q = pick(r, ["With damper A, does the motion settle (stay within 2% of the initial amplitude) sooner than with damper B? Answer yes or no.",
                     "Is the 2% settling time shorter with damper A than with damper B? Answer yes or no."])
        return finish_prompt(a + " " + q, r)

    def explain(p, gold, info):
        zA_, zB_ = cA / (2 * np.sqrt(k * m)), cB / (2 * np.sqrt(k * m))
        tA = _settling_time(m, k, cA, x0, v0)
        tB = _settling_time(m, k, cB, x0, v0)
        return (f"The damping ratios are {fmt(zA_)} for A and {fmt(zB_)} for B (natural frequency {fmt(wn)} rad/s). "
                "Settling is fastest near critical damping: too little damping leaves slow decaying oscillations and too much makes a slow creep. "
                f"Computing the last time |x| exceeds 2% of the initial amplitude gives about {fmt(tA)} s for A and {fmt(tB)} s for B.")

    return Scenario("spring", "compare_damping", P, dict(x0=0.01, v0=0.01), "bool", "", 0.0, "formula",
                    solve, prompt, explain)


@question("spring", "min_stiffness")
def spring_min_k(rng, ood):
    sm = Sampler("spring", rng, ood)
    sm.plan(["m", "zeta", "v0", "X"])
    m = sm("m")
    v0 = abs(sm("v0")) or 0.5
    X = sm("X")
    kref = m * (v0 / X) ** 2
    c = sig(2 * rng.uniform(0.0, 0.8) * np.sqrt(kref * m))
    P = dict(m=m, c=c, v0=v0, X=X)

    def maxd(k):
        return _spring_maxdisp(m, k, c, 0.0, v0)

    def solve(sets):
        lo, hi = 1e-6, kref * 4
        if maxd(hi) > X:
            return Solved([None])
        for _ in range(80):
            mid = np.sqrt(lo * hi)
            if maxd(mid) <= X:
                hi = mid
            else:
                lo = mid
        return Solved([float(hi)])

    def prompt(p, r):
        a = pick(r, ["A mass of {m} kg sits at the equilibrium of a spring with a damper (c = {c} N s/m). It is hit and starts moving at {v0} m/s. ",
                     "A {m} kg block at rest at equilibrium, attached to a spring and a damper with c = {c} N s/m, suddenly gets a velocity of {v0} m/s. "])
        q = pick(r, ["What is the smallest spring stiffness (N/m) that keeps the displacement at or below {X} m?",
                     "Find the minimum spring constant k so that the block never moves more than {X} m from equilibrium."])
        return finish_prompt((a + q).format(**p), r)

    def explain(p, gold, info):
        return (f"Without damping the peak would be v0 sqrt(m/k), which needs k = m (v0/X)^2 = {fmt(kref, 4)} N/m. "
                f"The damper takes some energy before the first peak, so a softer spring is enough. "
                f"Searching for the k that makes the first peak exactly {fmt(X)} m gives {fmt(gold, 4)} N/m.")

    return Scenario("spring", "min_stiffness", P, {}, "num", "N/m", 0.0, "inverse", solve, prompt, explain,
                    ensemble=False)


# ----------------------------------------------------------------------------
# Projectile with quadratic drag
# ----------------------------------------------------------------------------
RANGES["projectile"] = dict(
    m=(0.05, 10.0, 0.005, 100.0, True),
    d=(0.02, 0.3, 0.005, 1.0, True),
    v0=(5.0, 80.0, 1.0, 300.0, True),
    angle=(10.0, 80.0, 1.0, 89.0, False),
    h0=(0.0, 20.0, None, 200.0, False),
)
CD_SPHERE = 0.47
PROJ_SETUP = [
    "A ball of mass {m} kg and diameter {d} m is launched at {v0} m/s, {angle} degrees above horizontal, from a height of {h0} m. "
    "Air drag is quadratic with drag coefficient 0.47 and air density 1.225 kg/m^3. g = 9.81 m/s^2.",
    "A sphere ({m} kg, {d} m across) is thrown from {h0} m above flat ground with speed {v0} m/s at an angle of {angle} degrees. "
    "Include air resistance F = (1/2) rho Cd A v^2 with rho = 1.225 kg/m^3 and Cd = 0.47. Take g = 9.81 m/s^2.",
]


def _kdrag(m, d):
    return 0.5 * S.RHO0 * CD_SPHERE * np.pi * d * d / 4 / m


def _proj_flight(sets, v_key="v0", a_key="angle"):
    """Batched projectile run until landing. Returns per copy dict of results."""
    p0 = sets[0]
    kd = np.array([_kdrag(s["m"], s["d"]) for s in sets])
    v0 = np.array([s[v_key] for s in sets])
    ang = np.radians([s[a_key] for s in sets])
    h0 = np.array([s["h0"] for s in sets])
    vy = v0 * np.sin(ang)
    t_up = float(np.max((vy + np.sqrt(vy**2 + 2 * 9.81 * h0)) / 9.81)) * 1.05 + 0.05
    Y0 = np.stack([0 * v0, h0, v0 * np.cos(ang), vy], axis=1)
    tr = integrate(S.projectile_rhs, Y0, t_up, dict(g=9.81, kdrag=kd), rtol=1e-10, atol=1e-10)
    land = crossings(tr, lambda Y: Y[:, 1, :], t0=1e-9, direction=-1, n_grid=3000)
    apex = crossings(tr, lambda Y: Y[:, 3, :], t0=0.0, direction=-1, n_grid=3000)
    res = []
    for i in range(len(sets)):
        if len(land[i]) == 0:
            res.append(None)
            continue
        tl = land[i][-1]
        ta = apex[i][0] if len(apex[i]) else 0.0
        res.append(dict(t_land=tl, range=tr.at(tl)[i, 0], t_apex=ta,
                        h_max=max(tr.at(ta)[i, 1], h0[i]), traj=tr, idx=i))
    return res


def _proj_sample(sm):
    sm.plan(["m", "d", "v0", "angle", "h0"])
    return dict(m=sm("m"), d=sm("d"), v0=sm("v0"), angle=sm("angle"), h0=sm("h0"))


def _proj_context(p):
    kd = _kdrag(p["m"], p["d"])
    vt = np.sqrt(9.81 / kd)
    ratio = p["v0"] / vt
    s = (f"The drag constant is k = rho Cd A / (2m) = {fmt(kd, 3)} 1/m, so the terminal speed is sqrt(g/k) = {fmt(vt)} m/s. "
         f"The launch speed is {fmt(ratio, 2)} times the terminal speed, ")
    s += "so drag matters a lot. " if ratio > 0.5 else "so drag is a modest correction. "
    return s + "There is no closed form with quadratic drag, so I integrate the equations of motion numerically."


PROJ_IC = dict(v0=0.1, angle=0.5, h0=0.1)


def _proj_scenario(qtype, P, kind, units, floor, solve, qtext, tail, method="numeric"):
    def prompt(p, r):
        return finish_prompt(pick(r, PROJ_SETUP).format(**p) + " " + pick(r, qtext).format(**p), r)

    def explain(p, gold, info):
        return _proj_context(p) + " " + tail(p, gold, info)

    return Scenario("projectile", qtype, P, dict(PROJ_IC), kind, units, floor, method, solve, prompt, explain)


def _num(x):
    return None if x is None else float(x)


@question("projectile", "max_height")
def proj_h(rng, ood):
    P = _proj_sample(Sampler("projectile", rng, ood))
    return _proj_scenario("max_height", P, "num", "m", 0.05, lambda sets: Solved([_num(r and r["h_max"]) for r in _proj_flight(sets)]),
                          ["What is the maximum height above the ground, in metres?", "How high does it rise above the ground?"],
                          lambda p, g, i: f"The top of the path is where the vertical velocity is zero, at height {fmt(g, 4)} m.")


@question("projectile", "range")
def proj_range(rng, ood):
    P = _proj_sample(Sampler("projectile", rng, ood))
    return _proj_scenario("range", P, "num", "m", 0.05, lambda sets: Solved([_num(r and r["range"]) for r in _proj_flight(sets)]),
                          ["How far from the launch point does it land, measured horizontally, in metres?",
                           "What is the horizontal range when it hits the ground?"],
                          lambda p, g, i: f"Following the path until the height returns to zero gives a range of {fmt(g, 4)} m.")


@question("projectile", "flight_time")
def proj_time(rng, ood):
    P = _proj_sample(Sampler("projectile", rng, ood))
    return _proj_scenario("flight_time", P, "num", "s", 0.01, lambda sets: Solved([_num(r and r["t_land"]) for r in _proj_flight(sets)]),
                          ["How long is it in the air before hitting the ground, in seconds?", "What is the time of flight?"],
                          lambda p, g, i: f"It lands after {fmt(g, 4)} s.")


@question("projectile", "height_at_t")
def proj_height_t(rng, ood):
    P = _proj_sample(Sampler("projectile", rng, ood))
    base = _proj_flight([P])[0]
    if base is None:
        return None
    P["t"] = sig(rng.uniform(0.1, 0.9) * base["t_land"])

    def solve(sets):
        out = []
        for r, s in zip(_proj_flight(sets), sets):
            out.append(None if r is None or s["t"] > r["t_land"] else float(r["traj"].at(s["t"])[r["idx"], 1]))
        return Solved(out)

    return _proj_scenario("height_at_t", P, "num", "m", 0.05, solve,
                          ["What is its height above the ground at t = {t} s?", "Find the height at time {t} s after launch, in metres."],
                          lambda p, g, i: f"At t = {fmt(p['t'])} s it is still in the air, at {fmt(g, 4)} m.")


@question("projectile", "clears_wall")
def proj_wall(rng, ood):
    P = _proj_sample(Sampler("projectile", rng, ood))
    base = _proj_flight([P])[0]
    if base is None:
        return None
    D = sig(rng.uniform(0.2, 1.1) * base["range"])
    tr, i = base["traj"], 0
    cx = crossings(tr, lambda Y: Y[:, 0, :] - D, t0=0.0, direction=1)[0]
    y_at = tr.at(cx[0])[0, 1] if len(cx) and cx[0] < base["t_land"] else 0.0
    H = sig(max(0.1, rng.uniform(0.5, 1.5) * max(y_at, 0.5)))
    P.update(D=D, H=H)

    def solve(sets):
        out = []
        for r, s in zip(_proj_flight(sets), sets):
            if r is None:
                out.append(None)
                continue
            c = crossings(r["traj"], lambda Y: Y[:, 0, :] - D, t0=0.0, direction=1)[r["idx"]]
            if len(c) == 0 or c[0] > r["t_land"]:
                out.append(False)
            else:
                out.append(bool(r["traj"].at(c[0])[r["idx"], 1] > H))
        return Solved(out)

    return _proj_scenario("clears_wall", P, "bool", "", 0.0, solve,
                          ["A thin wall {H} m tall stands {D} m away. Does the ball pass over it? Answer yes or no.",
                           "Is the ball still higher than {H} m when it is {D} m downrange (so it clears a wall of that height there)? Answer yes or no."],
                          lambda p, g, i: f"I find the height when the ball is {fmt(p['D'])} m downrange and compare it with {fmt(p['H'])} m. " +
                          ("It clears the wall." if g else "It does not clear the wall."))


@question("projectile", "compare_angles")
def proj_compare(rng, ood):
    P = _proj_sample(Sampler("projectile", rng, ood))
    aA = P.pop("angle")
    aB = sig(np.clip(aA + rng.uniform(-25, 25), 5, 85))
    P.update(angleA=aA, angleB=aB)

    def solve(sets):
        A = _proj_flight([dict(s, angle=s["angleA"]) for s in sets])
        B = _proj_flight([dict(s, angle=s["angleB"]) for s in sets])
        return Solved([None if a is None or b is None else bool(a["range"] > b["range"]) for a, b in zip(A, B)])

    def prompt(p, r):
        setup = pick(r, PROJ_SETUP).replace("{angle}", "theta").format(**p)
        q = pick(r, ["Compare launch angle A = {angleA} degrees with B = {angleB} degrees. Does A land farther away than B? Answer yes or no.",
                     "Two launch angles are tried, {angleA} degrees (A) and {angleB} degrees (B). Is the range with A longer? Answer yes or no."])
        return finish_prompt(setup + " " + q.format(**p), r)

    def explain(p, gold, info):
        return (_proj_context(dict(p, angle=p["angleA"])) + " With drag the best angle is below 45 degrees. I compute both ranges. " +
                ("A goes farther." if gold else "A does not go farther."))

    return Scenario("projectile", "compare_angles", P, dict(v0=0.1, angleA=0.5, angleB=0.5, h0=0.1), "bool", "", 0.0,
                    "numeric", solve, prompt, explain)


@question("projectile", "min_speed_for_range")
def proj_min_speed(rng, ood):
    P = _proj_sample(Sampler("projectile", rng, ood))
    base = _proj_flight([P])[0]
    if base is None:
        return None
    R = sig(base["range"])
    del P["v0"]
    P["R"] = R

    def rng_at(v):
        r = _proj_flight([dict(P, v0=v)])[0]
        return -1.0 if r is None else r["range"]

    def solve(sets):
        lo, hi = 0.01, 2000.0
        if rng_at(hi) < R:
            return Solved([None])
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if rng_at(mid) >= R:
                hi = mid
            else:
                lo = mid
        return Solved([float(hi)])

    def prompt(p, r):
        setup = pick(r, PROJ_SETUP).replace("{v0}", "v0").format(**p)
        q = pick(r, ["What is the smallest launch speed v0 (m/s) that makes it land at least {R} m away?",
                     "Find the minimum v0 needed for a range of {R} m."])
        return finish_prompt(setup + " " + q.format(**p), r)

    def explain(p, gold, info):
        nd = np.sqrt(9.81 * R / np.sin(2 * np.radians(p["angle"])))
        return (f"Without drag and from ground level, v0 = sqrt(g R / sin 2 theta) = {fmt(nd)} m/s would do. "
                "Drag shortens the range, so more speed is needed. The range grows with v0, so I search for the speed that gives "
                f"exactly {fmt(R)} m: {fmt(gold, 4)} m/s.")

    return Scenario("projectile", "min_speed_for_range", P, {}, "num", "m/s", 0.0, "inverse", solve, prompt, explain,
                    ensemble=False)


# ----------------------------------------------------------------------------
# Cart pole (Gymnasium dynamics)
# ----------------------------------------------------------------------------
RANGES["cartpole"] = dict(
    mc=(0.5, 2.0, 0.1, 10.0, True),
    mp=(0.05, 0.5, 0.01, 2.0, True),
    l=(0.25, 1.0, 0.05, 3.0, True),
    F=(-10.0, 10.0, -50.0, 50.0, False),
    th0=(-15.0, 15.0, -60.0, 60.0, False),
    w0=(-0.5, 0.5, -3.0, 3.0, False),
    v0=(-0.5, 0.5, -3.0, 3.0, False),
    x0=(-1.0, 1.0, -2.0, 2.0, False),
    t=(0.2, 3.0, None, 10.0, False),
    tc=(2.0, 10.0, None, 30.0, False),
    gain=(0.2, 2.0, 0.05, 5.0, True),
)
CP_SETUP = [
    "A cart of mass {mc} kg carries a uniform pole of mass {mp} kg and half length {l} m on a frictionless hinge "
    "(Gymnasium CartPole equations, g = 9.8 m/s^2, angle measured from upright, positive leaning toward +x).",
    "Cart pole system: cart mass {mc} kg, pole mass {mp} kg, pole half length {l} m, no friction, g = 9.8 m/s^2. "
    "The pole angle is zero when upright and positive when it leans toward +x.",
]


def _cp_sample(sm, extra):
    sm.plan(["mc", "mp", "l"] + extra)
    return dict(mc=sm("mc"), mp=sm("mp"), l=sm("l"))


def _cp_run(sets, t, gains_key=None):
    p0 = sets[0]
    pp = dict(mc=p0["mc"], mp=p0["mp"], l=p0["l"], g=9.8)
    if gains_key is None:
        pp["F"] = np.array([s.get("F", 0.0) for s in sets])
    else:
        for i, k in enumerate(("kx", "kv", "kth", "kw")):
            pp[k] = np.array([s[gains_key][i] for s in sets])
        pp["Fmax"] = 10.0
    Y0 = np.array([[s.get("x0", 0.0), s["v0"], np.radians(s["th0"]), s["w0"]] for s in sets])
    return integrate(cartpole_rhs_wrap, Y0, t, pp), Y0


def cartpole_rhs_wrap(t, Y, p):
    return S.cartpole_rhs(t, Y, p)


CP_START = "At t = 0 the cart is at x = {x0} m moving at {v0} m/s, and the pole is at {th0} degrees with angular velocity {w0} rad/s."
CP_SCALE = np.array([1.0, 1.0, 1.0, 1.0])


def _cp_open(rng, ood, qtype):
    sm = Sampler("cartpole", rng, ood)
    P = _cp_sample(sm, ["F", "th0", "w0", "v0", "t"])
    P.update(F=sm("F"), th0=sm("th0"), w0=sm("w0"), v0=sm("v0"), x0=0.0, t=sm("t"))
    if rng.random() < 0.35:
        # balanced almost exactly upright: which way it falls, and when, depends on tiny errors
        P.update(F=sig(rng.uniform(-0.05, 0.05)), th0=sig(rng.choice([-1, 1]) * rng.uniform(0.01, 0.3)),
                 w0=sig(rng.uniform(-0.002, 0.002)), v0=sig(rng.uniform(-0.05, 0.05)))
        if not sm.ood:
            P["t"] = sig(rng.uniform(1.5, 3.0))
    return P


def _cp_context(p):
    wf = np.sqrt(9.8 / (p["l"] * (4.0 / 3.0 - p["mp"] / (p["mc"] + p["mp"]))))
    return (f"Near upright the pole is unstable: small tilts grow like exp(lambda t) with lambda = sqrt(g / (l (4/3 - mp/(mc+mp)))) "
            f"= {fmt(wf)} 1/s. The full nonlinear equations have no closed form, so I integrate them.")


@question("cartpole", "angle_at_t")
def cp_angle(rng, ood):
    P = _cp_open(rng, ood, "angle_at_t")

    def solve(sets):
        tr, Y0 = _cp_run(sets, P["t"])
        return Solved([float(wrap_deg(np.degrees(y[2]))) for y in tr.final], Y0, tr.final, P["t"])

    def prompt(p, r):
        a = pick(r, CP_SETUP).format(**p) + " " + CP_START.format(**p)
        q = pick(r, ["A constant horizontal force of {F} N pushes the cart. What is the pole angle at t = {t} s, in degrees (wrapped to -180 to 180)?",
                     "The cart is pushed with a steady {F} N force and nothing else acts. Find the pole angle in degrees at t = {t} s."])
        return finish_prompt(a + " " + q.format(**p), r)

    def explain(p, gold, info):
        return _cp_context(p) + " " + _nominal(info, gold, f"This gives {fmt(gold, 4)} degrees.", f"The nominal start gives {fmt(gold, 4)} degrees.")

    return Scenario("cartpole", "angle_at_t", P, dict(th0=0.5, w0=0.01, v0=0.01), "num", "deg", 3.0, "numeric", solve,
                    prompt, explain, char_time=1.0, horizon=P["t"], periodic=360.0)


@question("cartpole", "cart_x_at_t")
def cp_x(rng, ood):
    P = _cp_open(rng, ood, "cart_x_at_t")

    def solve(sets):
        tr, Y0 = _cp_run(sets, P["t"])
        return Solved([float(y[0]) for y in tr.final], Y0, tr.final, P["t"])

    def prompt(p, r):
        a = pick(r, CP_SETUP).format(**p) + " " + CP_START.format(**p)
        q = pick(r, ["A constant force of {F} N acts on the cart. Where is the cart (x, in metres) at t = {t} s?",
                     "With a steady push of {F} N on the cart, find the cart position at t = {t} s."])
        return finish_prompt(a + " " + q.format(**p), r)

    def explain(p, gold, info):
        a0 = p["F"] / (p["mc"] + p["mp"])
        return (f"If the pole stayed fixed the cart would accelerate at F/(mc+mp) = {fmt(a0)} m/s^2, but the pole motion pushes back on it. " +
                _cp_context(p) + " " + _nominal(info, gold, f"The cart ends at x = {fmt(gold, 4)} m.", f"The nominal start gives x = {fmt(gold, 4)} m."))

    return Scenario("cartpole", "cart_x_at_t", P, dict(th0=0.5, w0=0.01, v0=0.01), "num", "m", 0.02, "numeric", solve,
                    prompt, explain, char_time=1.0, horizon=P["t"])


@question("cartpole", "energy_at_t")
def cp_energy(rng, ood):
    P = _cp_open(rng, ood, "energy_at_t")

    def solve(sets):
        tr, Y0 = _cp_run(sets, P["t"])
        E = [float(S.cartpole_energy(*y, P["mc"], P["mp"], P["l"], 9.8)) for y in tr.final]
        return Solved(E, Y0, tr.final, P["t"])

    E0 = float(S.cartpole_energy(0.0, P["v0"], np.radians(P["th0"]), P["w0"], P["mc"], P["mp"], P["l"], 9.8))

    def prompt(p, r):
        a = pick(r, CP_SETUP).format(**p) + " " + CP_START.format(**p)
        q = pick(r, ["A constant force of {F} N pushes the cart. What is the total mechanical energy at t = {t} s "
                     "(kinetic energy plus pole potential energy, with zero potential at the hinge height), in J?"])
        return finish_prompt(a + " " + q.format(**p), r)

    def explain(p, gold, info):
        return (f"The starting energy is {fmt(E0, 4)} J. The force does work F times the cart displacement, so "
                "E(t) = E(0) + F x(t), and I need x(t) from the simulation. " + _cp_context(p) + " " +
                _nominal(info, gold, f"This gives E = {fmt(gold, 4)} J.", f"The nominal start gives {fmt(gold, 4)} J."))

    return Scenario("cartpole", "energy_at_t", P, dict(th0=0.5, w0=0.01, v0=0.01), "num", "J",
                    0.02 * P["mp"] * 9.8 * P["l"], "numeric", solve, prompt, explain, char_time=1.0, horizon=P["t"])


def _cp_gains(rng, sm, P):
    K = S.cartpole_lqr(P["mc"], P["mp"], P["l"], 9.8)
    return [sig(K[i] * sm("gain")) for i in range(4)]


def _cp_controlled(sets, t, key):
    tr, Y0 = _cp_run(sets, t, gains_key=key)
    ts = np.linspace(0, t, 4000)
    Y = tr.at(ts)
    return tr, Y0, Y


def _gain_text(g):
    return f"u = {g[0]} x + {g[1]} x' + {g[2]} theta + {g[3]} theta' (theta in radians), clipped to +/-10 N"


@question("cartpole", "survives_controller")
def cp_survive(rng, ood):
    sm = Sampler("cartpole", rng, ood)
    P = _cp_sample(sm, ["th0", "w0", "x0", "tc", "gain"])
    P.update(th0=sm("th0"), w0=sm("w0"), v0=sm("v0"), x0=sm("x0"), t=sm("tc"))
    P["K"] = _cp_gains(rng, sm, P)

    def solve(sets):
        tr, Y0, Y = _cp_controlled(sets, P["t"], "K")
        ok = [bool(np.all(np.abs(Y[i, 2]) <= np.radians(12)) and np.all(np.abs(Y[i, 0]) <= 2.4)) for i in range(len(sets))]
        return Solved(ok, Y0, tr.final, P["t"])

    def prompt(p, r):
        a = pick(r, CP_SETUP).format(**p) + " " + CP_START.format(**p)
        q = (f" A feedback controller applies force {_gain_text(p['K'])}. Does the pole stay within 12 degrees of upright and the cart "
             f"within 2.4 m of the origin for the whole first {p['t']} s? Answer yes or no.")
        return finish_prompt(a + q, r)

    def explain(p, gold, info):
        return ("These are the Gymnasium CartPole failure limits. The controller pushes the cart under the pole, but the force saturates at 10 N "
                "and poorly balanced gains can let the cart drift or the pole oscillate. I simulate the closed loop and check both limits. " +
                _nominal(info, gold, "It " + ("stays" if gold else "does not stay") + " within the limits.",
                         "The nominal start " + ("stays" if gold else "does not stay") + " within the limits."))

    return Scenario("cartpole", "survives_controller", P, dict(th0=0.5, w0=0.01, v0=0.01, x0=0.01), "bool", "", 0.0,
                    "numeric", solve, prompt, explain, char_time=1.0, horizon=P["t"])


@question("cartpole", "compare_controllers")
def cp_compare(rng, ood):
    sm = Sampler("cartpole", rng, ood)
    P = _cp_sample(sm, ["th0", "w0", "x0", "tc", "gain"])
    P.update(th0=sm("th0"), w0=sm("w0"), v0=sm("v0"), x0=sm("x0"), t=sm("tc"))
    P["KA"] = _cp_gains(rng, sm, P)
    P["KB"] = _cp_gains(rng, sm, P)

    def solve(sets):
        n = len(sets)
        tr, Y0, Y = _cp_controlled([dict(s, K=s["KA"]) for s in sets] + [dict(s, K=s["KB"]) for s in sets], P["t"], "K")
        mx = np.max(np.abs(Y[:, 2, :]), axis=1)
        return Solved([bool(mx[i] < mx[n + i]) for i in range(n)], Y0[:n], tr.final[:n], P["t"])

    def prompt(p, r):
        a = pick(r, CP_SETUP).format(**p) + " " + CP_START.format(**p)
        q = (f" Controller A applies {_gain_text(p['KA'])}. Controller B applies {_gain_text(p['KB'])}. Over the first {p['t']} s, "
             "does A keep the largest pole angle smaller than B does? Answer yes or no.")
        return finish_prompt(a + q, r)

    def explain(p, gold, info):
        return ("Higher angle gains react harder to tilt, but saturation at 10 N limits how much that helps. I simulate both closed loops from "
                "the same start and compare the peak pole angle. " + ("A gives the smaller peak." if gold else "A does not give the smaller peak."))

    return Scenario("cartpole", "compare_controllers", P, dict(th0=0.5, w0=0.01, v0=0.01, x0=0.01), "bool", "", 0.0,
                    "numeric", solve, prompt, explain, char_time=1.0, horizon=P["t"])


# ----------------------------------------------------------------------------
# Two body orbit around Earth (closed form propagation)
# ----------------------------------------------------------------------------
RANGES["orbit"] = dict(
    h0=(200.0, 2000.0, 120.0, 36000.0, True),
    vf=(0.8, 1.6, 0.6, 2.2, False),
    gam=(-10.0, 10.0, -40.0, 40.0, False),
    n_orb=(0.1, 10.0, None, 200.0, True),
)
ORB_SETUP = [
    "A satellite is at an altitude of {h0} km above Earth (radius 6378 km, GM = 398600 km^3/s^2) moving at {v0} km/s with a flight path angle of {gam} degrees above the local horizontal.",
    "At t = 0 a spacecraft is {h0} km above Earth's surface, with speed {v0} km/s directed {gam} degrees above horizontal. Use GM = 398600 km^3/s^2, Earth radius 6378 km, no drag and no other bodies.",
]


def _orb_sample(sm, extra=()):
    sm.plan(["h0", "vf", "gam", *extra])
    h0 = sm("h0")
    v0 = sig(sm("vf") * np.sqrt(S.MU_EARTH / (S.R_EARTH + h0)), 4)
    return dict(h0=h0, v0=v0, gam=sm("gam"))


def _el(s):
    return S.orbit_elements(S.R_EARTH + s["h0"], s["v0"], np.radians(s["gam"]))


def _orb_context(p):
    r0 = S.R_EARTH + p["h0"]
    vc, ve = np.sqrt(S.MU_EARTH / r0), np.sqrt(2 * S.MU_EARTH / r0)
    el = _el(p)
    s = (f"At r = {fmt(r0, 4)} km the circular speed is {fmt(vc, 4)} km/s and escape speed is {fmt(ve, 4)} km/s. "
         f"The specific energy v^2/2 - GM/r is {fmt(el['eps'], 4)} km^2/s^2")
    if el["eps"] < 0:
        s += (f", so the orbit is bound with semi major axis a = -GM/(2E) = {fmt(el['a'], 5)} km and eccentricity {fmt(el['e'], 3)}.")
    else:
        s += ", so it is not bound."
    return s


ORB_IC = dict(h0=1.0, v0=0.01, gam=0.1)


def _orb_scenario(qtype, P, kind, units, floor, fn, qtext, tail, method="closed_form", horizon=None, char=None):
    def solve(sets):
        return Solved([fn(s) for s in sets])

    def prompt(p, r):
        return finish_prompt(pick(r, ORB_SETUP).format(**p) + " " + pick(r, qtext).format(**p), r)

    def explain(p, gold, info):
        return _orb_context(p) + " " + tail(p, gold, info)

    return Scenario("orbit", qtype, P, dict(ORB_IC), kind, units, floor, method, solve, prompt, explain,
                    horizon=horizon, char_time=char, extra=dict(time_unit="min"))


def _bound_ok(P, margin=100.0):
    el = _el(P)
    return el["eps"] < 0 and el["rp"] > S.R_EARTH + margin


@question("orbit", "period")
def orb_period(rng, ood):
    P = _orb_sample(Sampler("orbit", rng, ood))
    if not _bound_ok(P):
        return None

    def f(s):
        el = _el(s)
        return float(2 * np.pi * np.sqrt(el["a"] ** 3 / S.MU_EARTH) / 60) if el["eps"] < 0 else None

    return _orb_scenario("period", P, "num", "min", 0.1, f,
                         ["What is the orbital period in minutes?", "How long does one orbit take, in minutes?"],
                         lambda p, g, i: f"Kepler's third law gives T = 2 pi sqrt(a^3/GM) = {fmt(g, 4)} minutes.")


@question("orbit", "apoapsis_alt")
def orb_apo(rng, ood):
    P = _orb_sample(Sampler("orbit", rng, ood))
    if not _bound_ok(P):
        return None

    def f(s):
        el = _el(s)
        return float(el["a"] * (1 + el["e"]) - S.R_EARTH) if el["eps"] < 0 else None

    return _orb_scenario("apoapsis_alt", P, "num", "km", 10.0, f,
                         ["What is the highest altitude above the surface on this orbit, in km?", "Find the apoapsis altitude in km."],
                         lambda p, g, i: f"The apoapsis radius is a(1 + e), which is {fmt(g + S.R_EARTH, 5)} km, or {fmt(g, 4)} km above the surface.")


@question("orbit", "escapes")
def orb_escape(rng, ood):
    sm = Sampler("orbit", rng, ood)
    P = _orb_sample(sm)
    if "vf" not in sm.ood_keys:
        P["v0"] = sig(rng.uniform(1.25, 1.6) * np.sqrt(S.MU_EARTH / (S.R_EARTH + P["h0"])), 4)
    return _orb_scenario("escapes", P, "bool", "", 0.0, lambda s: bool(_el(s)["eps"] >= 0),
                         ["Does the spacecraft escape Earth's gravity? Answer yes or no.", "Is this an escape trajectory? Answer yes or no."],
                         lambda p, g, i: "It escapes if the energy is zero or positive. " + ("It escapes." if g else "It does not escape."))


@question("orbit", "crashes")
def orb_crash(rng, ood):
    P = _orb_sample(Sampler("orbit", rng, ood))

    def f(s):
        el = _el(s)
        return bool(el["rp"] < S.R_EARTH and (el["eps"] < 0 or s["gam"] < 0))

    def tail(p, g, i):
        el = _el(p)
        return (f"The periapsis radius is h^2/(GM (1 + e)) = {fmt(el['rp'], 5)} km against Earth's radius of 6378 km. " +
                ("The path dips below the surface, so it hits Earth." if g else "It does not hit Earth."))

    return _orb_scenario("crashes", P, "bool", "", 0.0, f,
                         ["Ignoring the atmosphere, does its path hit the Earth's surface? Answer yes or no.",
                          "Will the spacecraft strike the Earth (assume no air)? Answer yes or no."], tail)


@question("orbit", "altitude_at_t")
def orb_alt_t(rng, ood):
    sm = Sampler("orbit", rng, ood)
    P = _orb_sample(sm, extra=["n_orb"])
    if not _bound_ok(P):
        return None
    T = 2 * np.pi * np.sqrt(_el(P)["a"] ** 3 / S.MU_EARTH)
    P["t"] = sig(sm("n_orb") * T / 60)

    def f(s):
        try:
            r, _ = S.kepler_radius(S.R_EARTH + s["h0"], s["v0"], np.radians(s["gam"]), s["t"] * 60)
        except ValueError:
            return None
        return float(r - S.R_EARTH)

    def tail(p, g, i):
        s = (f"The period is {fmt(T / 60, 4)} minutes, so t = {fmt(p['t'])} minutes is {fmt(p['t'] * 60 / T, 3)} orbits. "
             "I solve Kepler's equation for the eccentric anomaly at that time and use r = a(1 - e cos E). ")
        if i["predictable"]:
            return s + f"The altitude is {fmt(g, 4)} km."
        return (s + f"The nominal start gives {fmt(g, 4)} km, but a 0.1% speed error changes the period slightly, and after "
                "this many orbits the timing error is a large part of an orbit.")

    return _orb_scenario("altitude_at_t", P, "num", "km", 10.0, f,
                         ["What is its altitude above the surface at t = {t} minutes, in km?",
                          "Find the altitude in km at time {t} min."], tail, method="formula",
                         horizon=P["t"], char=T / 60)


@question("orbit", "speed_at_t")
def orb_speed_t(rng, ood):
    sm = Sampler("orbit", rng, ood)
    P = _orb_sample(sm, extra=["n_orb"])
    if not _bound_ok(P):
        return None
    T = 2 * np.pi * np.sqrt(_el(P)["a"] ** 3 / S.MU_EARTH)
    P["t"] = sig(sm("n_orb") * T / 60)

    def f(s):
        try:
            return float(S.kepler_radius(S.R_EARTH + s["h0"], s["v0"], np.radians(s["gam"]), s["t"] * 60)[1])
        except ValueError:
            return None

    def tail(p, g, i):
        s = (f"t = {fmt(p['t'])} minutes is {fmt(p['t'] * 60 / T, 3)} orbits. I find the radius from Kepler's equation and the speed "
             "from vis viva, v^2 = GM (2/r - 1/a). ")
        return s + (f"The speed is {fmt(g, 4)} km/s." if i["predictable"] else f"The nominal start gives {fmt(g, 4)} km/s.")

    return _orb_scenario("speed_at_t", P, "num", "km/s", 0.01, f,
                         ["What is its speed at t = {t} minutes, in km/s?", "Find the speed at time {t} min."], tail,
                         method="formula", horizon=P["t"], char=T / 60)


@question("orbit", "min_dv_escape")
def orb_dv(rng, ood):
    sm = Sampler("orbit", rng, ood)
    sm.plan(["h0"])
    P = dict(h0=sm("h0"))

    def solve(sets):
        r = S.R_EARTH + P["h0"]
        return Solved([float(np.sqrt(2 * S.MU_EARTH / r) - np.sqrt(S.MU_EARTH / r))])

    def prompt(p, r):
        return finish_prompt(pick(r, [
            "A spacecraft is in a circular orbit {h0} km above Earth (radius 6378 km, GM = 398600 km^3/s^2). What is the smallest single impulsive burn, in km/s, that puts it on an escape trajectory?",
            "From a circular Earth orbit at {h0} km altitude (GM = 398600 km^3/s^2, R = 6378 km), find the minimum delta v needed to escape."]).format(**p), r)

    def explain(p, gold, info):
        r = S.R_EARTH + p["h0"]
        return (f"At r = {fmt(r, 5)} km the circular speed is sqrt(GM/r) = {fmt(np.sqrt(S.MU_EARTH / r), 4)} km/s and escape speed is "
                f"sqrt(2GM/r) = {fmt(np.sqrt(2 * S.MU_EARTH / r), 4)} km/s. The cheapest burn is along the velocity, so "
                f"delta v = {fmt(gold, 4)} km/s.")

    return Scenario("orbit", "min_dv_escape", P, {}, "num", "km/s", 0.0, "closed_form", solve, prompt, explain, ensemble=False)


# ----------------------------------------------------------------------------
# 1D rocket ascent
# ----------------------------------------------------------------------------
RANGES["rocket"] = dict(
    m0=(20.0, 2000.0, 5.0, 20000.0, True),
    pf=(0.5, 0.85, 0.3, 0.92, False),
    isp=(180.0, 300.0, 150.0, 450.0, False),
    twr=(1.5, 5.0, 1.15, 10.0, True),
    d=(0.1, 1.0, 0.05, 3.0, True),
)
ROCKET_CD = 0.5
ROCKET_SETUP = [
    "A single stage rocket launches straight up from rest at sea level. Liftoff mass {m0} kg, of which {mprop} kg is propellant. "
    "Thrust {thrust} N (constant), specific impulse {isp} s, body diameter {d} m, drag coefficient 0.5. "
    "Use an exponential atmosphere (1.225 kg/m^3 at sea level, scale height 8.5 km), gravity falling off as (6371 km / (6371 km + h))^2 from 9.80665 m/s^2.",
    "Vertical launch: a rocket of {m0} kg total ({mprop} kg of it propellant) with constant thrust {thrust} N and Isp {isp} s, diameter {d} m, Cd 0.5. "
    "Air density is 1.225 exp(-h / 8500 m) kg/m^3 and g = 9.80665 (6371 km / (6371 km + h))^2 m/s^2. It starts at rest on the ground.",
]


def simulate_rocket(m0, mprop, thrust, isp, d):
    CdA = ROCKET_CD * np.pi * d * d / 4
    mdot = thrust / (isp * S.G0)
    tb = mprop / mdot
    burn = integrate(S.rocket_rhs, [[0.0, 0.0, m0]], tb, dict(thrust=thrust, isp=isp, CdA=CdA), rtol=1e-10, atol=1e-8)
    hb, vb, _ = burn.final[0]
    out = dict(tb=tb, hb=hb, vb=vb, burn=burn)
    if vb <= 0:
        out.update(t_apex=tb, h_max=hb, coast=None)
        return out
    T_coast = 3 * vb / S.G0 + 60
    coast = integrate(S.rocket_rhs, [[hb, vb, m0 - mprop]], tb + T_coast, dict(thrust=0.0, isp=isp, CdA=CdA), t0=tb,
                      rtol=1e-10, atol=1e-8)
    c = crossings(coast, lambda Y: Y[:, 1, :], direction=-1, n_grid=4000)[0]
    ta = c[0] if len(c) else coast.t1
    out.update(t_apex=ta, h_max=coast.at(ta)[0, 0], coast=coast)
    return out


def rocket_speed_at(sim, t):
    if t <= sim["tb"]:
        return sim["burn"].at(t)[0, 1]
    return sim["coast"].at(t)[0, 1]


def _rk_sample(sm):
    sm.plan(["m0", "pf", "isp", "twr", "d"])
    m0 = sm("m0")
    return dict(m0=m0, mprop=sig(sm("pf") * m0), thrust=sig(sm("twr") * m0 * S.G0), isp=sm("isp"), d=sm("d"))


def _rk_run(p, thrust=None):
    return simulate_rocket(p["m0"], p["mprop"], p["thrust"] if thrust is None else thrust, p["isp"], p["d"])


def _rk_context(p, sim=None):
    mf = p["m0"] - p["mprop"]
    dv = S.tsiolkovsky(p["isp"], p["m0"], mf)
    tb = p["mprop"] * p["isp"] * S.G0 / p["thrust"]
    s = (f"The ideal delta v is Isp g0 ln(m0/mf) = {fmt(p['isp'])} x 9.807 x ln({fmt(p['m0'])}/{fmt(mf)}) = {fmt(dv, 4)} m/s, "
         f"and the burn lasts mprop Isp g0 / T = {fmt(tb, 4)} s with a liftoff thrust to weight ratio of {fmt(p['thrust'] / (p['m0'] * S.G0), 3)}. "
         f"Gravity loss is at most g0 tb = {fmt(S.G0 * tb, 4)} m/s, and drag takes more, so I integrate the ascent numerically.")
    return s


def _rk_scenario(qtype, P, kind, units, floor, solve, qtext, tail, method="numeric"):
    def prompt(p, r):
        setup = pick(r, ROCKET_SETUP)
        if "thrust" not in P:
            setup = setup.replace("{thrust} N", "T").replace("Thrust T", "Thrust T")
        return finish_prompt(setup.format(**p) + " " + pick(r, qtext).format(**p), r)

    def explain(p, gold, info):
        return tail(p, gold, info)

    return Scenario("rocket", qtype, P, {}, kind, units, floor, method, solve, prompt, explain, ensemble=False)


@question("rocket", "burnout_alt")
def rk_hb(rng, ood):
    P = _rk_sample(Sampler("rocket", rng, ood))
    return _rk_scenario("burnout_alt", P, "num", "m", 1.0, lambda s: Solved([float(_rk_run(P)["hb"])]),
                        ["What is its altitude at burnout, in metres?", "How high is the rocket when the propellant runs out?"],
                        lambda p, g, i: _rk_context(p) + f" At burnout the altitude is {fmt(g, 4)} m.")


@question("rocket", "burnout_speed")
def rk_vb(rng, ood):
    P = _rk_sample(Sampler("rocket", rng, ood))
    return _rk_scenario("burnout_speed", P, "num", "m/s", 0.5, lambda s: Solved([float(_rk_run(P)["vb"])]),
                        ["What is its speed at burnout, in m/s?", "Find the velocity when the engine cuts off."],
                        lambda p, g, i: _rk_context(p) + f" The burnout speed is {fmt(g, 4)} m/s.")


@question("rocket", "max_alt")
def rk_hmax(rng, ood):
    P = _rk_sample(Sampler("rocket", rng, ood))
    return _rk_scenario("max_alt", P, "num", "m", 1.0, lambda s: Solved([float(_rk_run(P)["h_max"])]),
                        ["What maximum altitude does it reach, in metres?", "How high does the rocket get before it starts falling?"],
                        lambda p, g, i: _rk_context(p) + " After burnout it coasts upward against gravity and drag until its speed is zero, "
                        f"at {fmt(g, 4)} m.")


@question("rocket", "speed_at_t")
def rk_v_t(rng, ood):
    P = _rk_sample(Sampler("rocket", rng, ood))
    sim = _rk_run(P)
    P["t"] = sig(rng.uniform(0.1, 0.95) * sim["t_apex"])
    return _rk_scenario("speed_at_t", P, "num", "m/s", 0.5, lambda s: Solved([float(rocket_speed_at(sim, P["t"]))]),
                        ["What is its upward speed at t = {t} s, in m/s?", "Find the velocity at t = {t} s after liftoff."],
                        lambda p, g, i: _rk_context(p) + f" At t = {fmt(p['t'])} s the speed is {fmt(g, 4)} m/s.")


@question("rocket", "ideal_dv")
def rk_dv(rng, ood):
    P = _rk_sample(Sampler("rocket", rng, ood))
    dv = float(S.tsiolkovsky(P["isp"], P["m0"], P["m0"] - P["mprop"]))
    return _rk_scenario("ideal_dv", P, "num", "m/s", 0.0, lambda s: Solved([dv]),
                        ["What is the ideal (Tsiolkovsky) delta v of this rocket, ignoring gravity and drag, in m/s?",
                         "Ignoring gravity and air, how much velocity change can the engine give?"],
                        lambda p, g, i: f"The rocket equation gives delta v = Isp g0 ln(m0/mf) = {fmt(p['isp'])} x 9.80665 x "
                                        f"ln({fmt(p['m0'])}/{fmt(p['m0'] - p['mprop'])}) = {fmt(g, 4)} m/s. Thrust level does not enter.",
                        method="closed_form")


@question("rocket", "reaches_alt")
def rk_reach(rng, ood):
    P = _rk_sample(Sampler("rocket", rng, ood))
    hmax = _rk_run(P)["h_max"]
    P["X"] = sig(rng.uniform(0.6, 1.4) * hmax)
    ans = bool(hmax >= P["X"])
    return _rk_scenario("reaches_alt", P, "bool", "", 0.0, lambda s: Solved([ans]),
                        ["Does it reach an altitude of {X} m? Answer yes or no.", "Will the rocket get at least {X} m high? Answer yes or no."],
                        lambda p, g, i: _rk_context(p) + f" The peak altitude comes out at {fmt(hmax, 4)} m, " +
                        ("which reaches the target." if g else "which falls short."))


@question("rocket", "compare_thrust")
def rk_compare(rng, ood):
    P = _rk_sample(Sampler("rocket", rng, ood))
    TA = P.pop("thrust")
    TB = sig(TA * rng.uniform(0.6, 1.6))
    TB = max(TB, sig(1.2 * P["m0"] * S.G0))
    P.update(TA=TA, TB=TB)
    hA, hB = _rk_run(P, TA)["h_max"], _rk_run(P, TB)["h_max"]

    def prompt(p, r):
        setup = pick(r, ROCKET_SETUP).replace("Thrust {thrust} N (constant)", "Constant thrust").replace(
            "constant thrust {thrust} N", "constant thrust").format(**p)
        q = pick(r, ["Engine A gives {TA} N and engine B gives {TB} N, same propellant and Isp. Does A reach a higher peak altitude than B? Answer yes or no.",
                     "Compare thrust A = {TA} N with thrust B = {TB} N. Does A take the rocket higher? Answer yes or no."])
        return finish_prompt(setup + " " + q.format(**p), r)

    def explain(p, gold, info):
        return ("Higher thrust burns the same propellant faster, which cuts gravity loss but raises speed in dense air and so drag loss. "
                f"Simulating both, A peaks at {fmt(hA, 4)} m and B at {fmt(hB, 4)} m.")

    return Scenario("rocket", "compare_thrust", P, {}, "bool", "", 0.0, "numeric", lambda s: Solved([bool(hA > hB)]), prompt,
                    explain, ensemble=False)


@question("rocket", "min_thrust")
def rk_min_thrust(rng, ood):
    P = _rk_sample(Sampler("rocket", rng, ood))
    X = sig(_rk_run(P)["h_max"])
    del P["thrust"]
    P["X"] = X

    def hmax(T):
        return _rk_run(P, T)["h_max"]

    def solve(sets):
        lo, hi = 1.0 * P["m0"] * S.G0, 30 * P["m0"] * S.G0
        if hmax(hi) < X:
            hi2 = 6 * P["m0"] * S.G0
            if hmax(hi2) < X:
                return Solved([None])
            hi = hi2
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if hmax(mid) >= X:
                hi = mid
            else:
                lo = mid
        return Solved([float(hi)])

    def prompt(p, r):
        setup = pick(r, ROCKET_SETUP).replace("Thrust {thrust} N (constant)", "Constant thrust T").replace(
            "constant thrust {thrust} N", "constant thrust T").format(**p)
        q = pick(r, ["What is the smallest constant thrust, in N, that lets it reach {X} m?",
                     "Find the minimum thrust T for a peak altitude of at least {X} m."])
        return finish_prompt(setup + " " + q.format(**p), r)

    def explain(p, gold, info):
        return (f"The thrust must exceed the liftoff weight {fmt(p['m0'] * S.G0, 4)} N. With the propellant fixed, more thrust means less gravity loss, "
                f"so the peak altitude rises with thrust over this range. Searching for the thrust that just reaches {fmt(X)} m gives "
                f"{fmt(gold, 4)} N.")

    return Scenario("rocket", "min_thrust", P, {}, "num", "N", 0.0, "inverse", solve, prompt, explain, ensemble=False)

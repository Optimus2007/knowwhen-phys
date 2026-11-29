"""Question generators for held out systems. These only ever appear in test_ood_systems."""
from __future__ import annotations

import numpy as np

from src.gen.q_train import _nominal, pick, simulate_rocket
from src.gen.render import finish_prompt
from src.gen.spec import RANGES, Sampler, Scenario, Solved, fmt, question, sig
from src.sims import systems as S
from src.sims.core import integrate, wrap_deg

# ----------------------------------------------------------------------------
# Double pendulum
# ----------------------------------------------------------------------------
RANGES["double_pendulum"] = dict(
    m1=(0.5, 2.0, None, None, True), m2=(0.5, 2.0, None, None, True),
    L1=(0.5, 1.5, None, None, True), L2=(0.5, 1.5, None, None, True),
    th1=(-170.0, 170.0, None, None, False), th2=(-170.0, 170.0, None, None, False),
    t=(2.0, 30.0, None, None, True),
)
DP_SETUP = [
    "A double pendulum has point masses m1 = {m1} kg and m2 = {m2} kg on light rods of length L1 = {L1} m and L2 = {L2} m, with g = 9.81 m/s^2 and no friction. "
    "Both arms start at rest, the upper arm at {th1} degrees and the lower arm at {th2} degrees from the downward vertical.",
    "Two point masses hang in a chain: {m1} kg on a {L1} m rod from a fixed pivot, then {m2} kg on a {L2} m rod from the first mass. g = 9.81 m/s^2, no friction. "
    "They are released from rest with the upper rod at {th1} degrees and the lower rod at {th2} degrees, both measured from straight down.",
]


def _dp_sample(rng):
    sm = Sampler("double_pendulum", rng, False)
    sm.plan([])
    return dict(m1=sm("m1"), m2=sm("m2"), L1=sm("L1"), L2=sm("L2"), th1=sm("th1"), th2=sm("th2"), t=sm("t"))


def _dp_run(sets):
    p = sets[0]
    pp = dict(m1=p["m1"], m2=p["m2"], L1=p["L1"], L2=p["L2"], g=9.81)
    Y0 = np.array([[np.radians(s["th1"]), np.radians(s["th2"]), 0.0, 0.0] for s in sets])
    return integrate(S.double_pendulum_rhs, Y0, p["t"], pp), Y0


def _dp_context(p):
    E = S.double_pendulum_energy(np.radians(p["th1"]), np.radians(p["th2"]), 0, 0, p["m1"], p["m2"], p["L1"], p["L2"], 9.81)
    Emin = -(p["m1"] + p["m2"]) * 9.81 * p["L1"] - p["m2"] * 9.81 * p["L2"]
    return (f"The total energy is {fmt(E, 4)} J, which is {fmt(E - Emin, 4)} J above the hanging rest state. "
            "At high energy a double pendulum is chaotic, so I integrate numerically and check how fast nearby starts separate.")


@question("double_pendulum", "angle2_at_t")
def dp_angle(rng, ood):
    P = _dp_sample(rng)

    def solve(sets):
        tr, Y0 = _dp_run(sets)
        return Solved([float(wrap_deg(np.degrees(y[1]))) for y in tr.final], Y0, tr.final, P["t"])

    def prompt(p, r):
        q = pick(r, ["What is the angle of the lower rod from the downward vertical at t = {t} s, in degrees between -180 and 180?",
                     "Find the lower arm angle at t = {t} s, wrapped to -180 to 180 degrees."])
        return finish_prompt(pick(r, DP_SETUP).format(**p) + " " + q.format(**p), r)

    def explain(p, gold, info):
        return _dp_context(p) + " " + _nominal(info, gold, f"Integrating gives {fmt(gold, 4)} degrees.",
                                               f"The nominal start gives {fmt(gold, 4)} degrees.")

    return Scenario("double_pendulum", "angle2_at_t", P, dict(th1=1.0, th2=1.0), "num", "deg", 3.0, "numeric", solve,
                    prompt, explain, char_time=2 * np.pi * np.sqrt(P["L1"] / 9.81), horizon=P["t"], periodic=360.0)


@question("double_pendulum", "energy_at_t")
def dp_energy(rng, ood):
    P = _dp_sample(rng)

    def solve(sets):
        return Solved([float(S.double_pendulum_energy(np.radians(s["th1"]), np.radians(s["th2"]), 0, 0, s["m1"], s["m2"],
                                                      s["L1"], s["L2"], 9.81)) for s in sets])

    def prompt(p, r):
        q = pick(r, ["What is the total mechanical energy at t = {t} s, taking zero potential energy at the pivot height, in J?"])
        return finish_prompt(pick(r, DP_SETUP).format(**p) + " " + q.format(**p), r)

    def explain(p, gold, info):
        return ("Even if the motion is chaotic, there is no friction, so the total energy is conserved and equals its starting value. "
                f"With zero velocity it is all potential: -(m1 + m2) g L1 cos th1 - m2 g L2 cos th2 = {fmt(gold, 4)} J.")

    m_g_l = (P["m1"] + P["m2"]) * 9.81 * P["L1"]
    return Scenario("double_pendulum", "energy_at_t", P, dict(th1=1.0, th2=1.0), "num", "J", 0.01 * m_g_l, "closed_form",
                    solve, prompt, explain, horizon=P["t"])


@question("double_pendulum", "flips_before_t")
def dp_flip(rng, ood):
    P = _dp_sample(rng)

    def solve(sets):
        tr, Y0 = _dp_run(sets)
        th2 = tr.at(np.linspace(0, P["t"], 6000))[:, 1, :]
        return Solved([bool(np.max(np.abs(x)) >= np.pi) for x in th2], Y0, tr.final, P["t"])

    def prompt(p, r):
        q = pick(r, ["Does the lower rod pass through the upward vertical (flip over) before t = {t} s? Answer yes or no."])
        return finish_prompt(pick(r, DP_SETUP).format(**p) + " " + q.format(**p), r)

    def explain(p, gold, info):
        return _dp_context(p) + " " + _nominal(info, gold, "The lower arm " + ("does" if gold else "does not") + " flip in that time.",
                                               "The nominal start " + ("does" if gold else "does not") + " flip.")

    return Scenario("double_pendulum", "flips_before_t", P, dict(th1=1.0, th2=1.0), "bool", "", 0.0, "numeric", solve,
                    prompt, explain, char_time=2 * np.pi * np.sqrt(P["L1"] / 9.81), horizon=P["t"])


# ----------------------------------------------------------------------------
# Acrobot (Gymnasium book dynamics)
# ----------------------------------------------------------------------------
RANGES["acrobot"] = dict(
    th1=(-170.0, 170.0, None, None, False), th2=(-170.0, 170.0, None, None, False),
    torque=(-1.0, 1.0, None, None, False), t=(2.0, 30.0, None, None, True),
)
AC_SETUP = ("An acrobot (the Gymnasium Acrobot model: two links of length 1 m and mass 1 kg, centres of mass at 0.5 m, moments of inertia 1 kg m^2, "
            "g = 9.8 m/s^2, no velocity limits) starts at rest with the first joint angle {th1} degrees from hanging down and the second joint "
            "angle {th2} degrees relative to the first link. ")


def _ac_sample(rng, torque=True):
    sm = Sampler("acrobot", rng, False)
    sm.plan([])
    return dict(th1=sm("th1"), th2=sm("th2"), torque=sm("torque") if torque else 0.0, t=sm("t"))


def _ac_run(sets):
    p = sets[0]
    Y0 = np.array([[np.radians(s["th1"]), np.radians(s["th2"]), 0.0, 0.0] for s in sets])
    return integrate(S.acrobot_rhs, Y0, p["t"], dict(torque=p["torque"])), Y0


@question("acrobot", "theta1_at_t")
def ac_theta(rng, ood):
    P = _ac_sample(rng)

    def solve(sets):
        tr, Y0 = _ac_run(sets)
        return Solved([float(wrap_deg(np.degrees(y[0]))) for y in tr.final], Y0, tr.final, P["t"])

    def prompt(p, r):
        return finish_prompt((AC_SETUP + "A constant torque of {torque} N m acts at the second joint. What is the first joint angle at t = {t} s, "
                              "in degrees between -180 and 180?").format(**p), r)

    def explain(p, gold, info):
        return ("The acrobot is a double pendulum driven at the elbow. Its motion is often chaotic, so I integrate the equations and check "
                "sensitivity. " + _nominal(info, gold, f"This gives {fmt(gold, 4)} degrees.", f"The nominal start gives {fmt(gold, 4)} degrees."))

    return Scenario("acrobot", "theta1_at_t", P, dict(th1=1.0, th2=1.0), "num", "deg", 3.0, "numeric", solve, prompt, explain,
                    char_time=2.0, horizon=P["t"], periodic=360.0)


@question("acrobot", "tip_reaches")
def ac_tip(rng, ood):
    P = _ac_sample(rng)

    def solve(sets):
        tr, Y0 = _ac_run(sets)
        Y = tr.at(np.linspace(0, P["t"], 6000))
        h = S.acrobot_tip_height(Y[:, 0, :], Y[:, 1, :]).max(axis=1)
        return Solved([bool(x > 1.0) for x in h], Y0, tr.final, P["t"])

    def prompt(p, r):
        return finish_prompt((AC_SETUP + "A constant torque of {torque} N m acts at the second joint. Does the tip rise more than 1 m above "
                              "the shoulder pivot (the Gymnasium goal) before t = {t} s? Answer yes or no.").format(**p), r)

    def explain(p, gold, info):
        return ("The tip height is -cos th1 - cos(th1 + th2). I integrate and track the highest point. " +
                _nominal(info, gold, "It " + ("does" if gold else "does not") + " reach the goal height.",
                         "The nominal start " + ("does" if gold else "does not") + " reach it."))

    return Scenario("acrobot", "tip_reaches", P, dict(th1=1.0, th2=1.0), "bool", "", 0.0, "numeric", solve, prompt, explain,
                    char_time=2.0, horizon=P["t"])


@question("acrobot", "energy_at_t")
def ac_energy(rng, ood):
    P = _ac_sample(rng, torque=False)

    def solve(sets):
        return Solved([float(S.acrobot_energy(np.radians(s["th1"]), np.radians(s["th2"]), 0.0, 0.0)) for s in sets])

    def prompt(p, r):
        return finish_prompt((AC_SETUP + "No torque is applied. What is the total mechanical energy at t = {t} s, with zero potential energy at "
                              "the shoulder pivot height, in J?").format(**p), r)

    def explain(p, gold, info):
        return ("With no torque and no friction, energy is conserved. Starting from rest it is all potential: "
                f"-(m1 lc1 + m2 l1) g cos th1 - m2 lc2 g cos(th1 + th2) = {fmt(gold, 4)} J.")

    return Scenario("acrobot", "energy_at_t", P, dict(th1=1.0, th2=1.0), "num", "J", 0.2, "closed_form", solve, prompt, explain,
                    horizon=P["t"])


# ----------------------------------------------------------------------------
# Planar circular restricted three body problem (Earth and Moon)
# ----------------------------------------------------------------------------
RANGES["cr3bp"] = dict(
    r0=(0.05, 0.6, None, None, True), f=(0.7, 1.3, None, None, False),
    phi=(0.0, 360.0, None, None, False), t=(1.0, 20.0, None, None, True),
)
R_E_N = S.R_EARTH / 384400.0
R_M_N = 1737.4 / 384400.0
CR_SETUP = ("In the planar circular restricted three body problem for the Earth and Moon (mass ratio mu = 0.01215, rotating frame, "
            "distance unit 384400 km, time unit 1/n so the Moon orbits in 2 pi), a small body starts {r0} distance units from Earth's centre "
            "at angle {phi} degrees from the Earth to Moon line, moving prograde perpendicular to that radius. Its speed in the rotating frame is {vrot} units. ")


def _cr_sample(rng):
    sm = Sampler("cr3bp", rng, False)
    sm.plan([])
    r0, f, phi, t = sm("r0"), sm("f"), sm("phi"), sm("t")
    vrot = sig(f * np.sqrt((1 - S.MU_EM) / r0) - r0, 4)
    return dict(r0=r0, phi=phi, vrot=vrot, t=t)


def _cr_state(s):
    mu = S.MU_EM
    ph = np.radians(s["phi"])
    x = -mu + s["r0"] * np.cos(ph)
    y = s["r0"] * np.sin(ph)
    return [x, y, -s["vrot"] * np.sin(ph), s["vrot"] * np.cos(ph)]


def _cr_run_one(s, t_end):
    """Integrate one copy, stopping on impact with Earth or Moon."""
    from scipy.integrate import solve_ivp
    mu = S.MU_EM

    def rhs(t, y):
        return S.cr3bp_rhs(t, y[None, :], dict(mu=mu))[0]

    def hit_e(t, y):
        return np.hypot(y[0] + mu, y[1]) - R_E_N
    hit_e.terminal = True

    def hit_m(t, y):
        return np.hypot(y[0] - 1 + mu, y[1]) - R_M_N
    hit_m.terminal = True
    sol = solve_ivp(rhs, (0, t_end), _cr_state(s), method="RK45", rtol=1e-10, atol=1e-12, dense_output=True,
                    events=[hit_e, hit_m])
    hit = sol.status == 1
    return sol, hit


@question("cr3bp", "dist_earth_at_t")
def cr_dist(rng, ood):
    P = _cr_sample(rng)

    def solve(sets):
        ans, ini, fin = [], [], []
        for s in sets:
            sol, hit = _cr_run_one(s, P["t"])
            y = sol.y[:, -1]
            ini.append(_cr_state(s))
            fin.append(y)
            ans.append(None if hit else float(np.hypot(y[0] + S.MU_EM, y[1])))
        return Solved(ans, np.array(ini), np.array(fin), P["t"])

    def prompt(p, r):
        return finish_prompt((CR_SETUP + "What is its distance from Earth's centre at t = {t} time units, in distance units?").format(**p), r)

    def explain(p, gold, info):
        return ("There is no closed form in the three body problem, so I integrate the rotating frame equations, which include Coriolis and "
                "centrifugal terms. Close passes near the Moon make the motion very sensitive. " +
                _nominal(info, gold, f"The distance is {fmt(gold, 4)} units.", f"The nominal start gives {fmt(gold, 4)} units."))

    return Scenario("cr3bp", "dist_earth_at_t", P, dict(r0=0.001, vrot=0.01, phi=0.1), "num", "", 0.01, "numeric", solve,
                    prompt, explain, char_time=2 * np.pi * P["r0"] ** 1.5, horizon=P["t"], extra=dict(time_unit="time unit"))


@question("cr3bp", "jacobi")
def cr_jacobi(rng, ood):
    P = _cr_sample(rng)

    def solve(sets):
        return Solved([float(S.jacobi_constant(*_cr_state(s), S.MU_EM)) for s in sets])

    def prompt(p, r):
        return finish_prompt((CR_SETUP + "What is its Jacobi constant C = x^2 + y^2 + 2(1 - mu)/r1 + 2 mu/r2 - v^2 at t = {t} time units?").format(**p), r)

    def explain(p, gold, info):
        return ("The Jacobi constant is conserved along any trajectory in this problem, so I evaluate it at the start: "
                f"C = {fmt(gold, 5)}.")

    return Scenario("cr3bp", "jacobi", P, dict(r0=0.001, vrot=0.01, phi=0.1), "num", "", 0.0, "closed_form", solve, prompt,
                    explain, horizon=P["t"])


@question("cr3bp", "leaves_region")
def cr_leave(rng, ood):
    P = _cr_sample(rng)
    P["X"] = sig(P["r0"] * rng.uniform(1.2, 2.5))

    def solve(sets):
        ans, ini, fin = [], [], []
        for s in sets:
            sol, hit = _cr_run_one(s, P["t"])
            ts = np.linspace(0, sol.t[-1], 4000)
            Y = sol.sol(ts)
            d = np.hypot(Y[0] + S.MU_EM, Y[1])
            ini.append(_cr_state(s))
            fin.append(sol.y[:, -1])
            ans.append(bool(np.max(d) > P["X"]))
        return Solved(ans, np.array(ini), np.array(fin), P["t"])

    def prompt(p, r):
        return finish_prompt((CR_SETUP + "Does it get farther than {X} distance units from Earth's centre before t = {t}? Answer yes or no.").format(**p), r)

    def explain(p, gold, info):
        return ("I integrate the rotating frame equations and track the distance from Earth. " +
                _nominal(info, gold, "It " + ("does" if gold else "does not") + " leave the region.",
                         "The nominal start " + ("does" if gold else "does not") + " leave."))

    return Scenario("cr3bp", "leaves_region", P, dict(r0=0.001, vrot=0.01, phi=0.1), "bool", "", 0.0, "numeric", solve,
                    prompt, explain, horizon=P["t"], extra=dict(time_unit="time unit"))


# ----------------------------------------------------------------------------
# Coupled oscillators
# ----------------------------------------------------------------------------
RANGES["coupled"] = dict(
    m=(0.1, 5.0, None, None, True), k=(1.0, 100.0, None, None, True), kc_frac=(0.02, 1.0, None, None, True),
    x10=(-0.2, 0.2, None, None, False), x20=(-0.2, 0.2, None, None, False), cycles=(0.2, 20.0, None, None, True),
)
CO_SETUP = ("Two equal masses of {m} kg slide without friction in a line: wall, spring k = {k} N/m, mass 1, coupling spring {kc} N/m, mass 2, "
            "spring k = {k} N/m, wall. All springs are relaxed when both displacements are zero. ")


def _co_sample(rng):
    sm = Sampler("coupled", rng, False)
    sm.plan([])
    m, k = sm("m"), sm("k")
    return dict(m=m, k=k, kc=sig(sm("kc_frac") * k)), sm


@question("coupled", "x1_at_t")
def co_x1(rng, ood):
    P, sm = _co_sample(rng)
    P.update(x10=sm("x10"), x20=sm("x20"))
    w1, w2 = S.coupled_modes(P["m"], P["k"], P["kc"])
    P["t"] = sig(sm("cycles") * 2 * np.pi / w1)

    def solve(sets):
        return Solved([float(S.coupled_x1(s["t"], P["m"], P["k"], P["kc"], s["x10"], s["x20"])) for s in sets])

    def prompt(p, r):
        return finish_prompt((CO_SETUP + "Both start at rest with x1 = {x10} m and x2 = {x20} m. What is x1 at t = {t} s?").format(**p), r)

    def explain(p, gold, info):
        return (f"The normal modes are in phase at sqrt(k/m) = {fmt(w1, 4)} rad/s and out of phase at sqrt((k + 2kc)/m) = {fmt(w2, 4)} rad/s. "
                "From rest, x1 = ((x1 + x2)/2) cos(w1 t) + ((x1 - x2)/2) cos(w2 t), with the starting values. "
                f"At t = {fmt(p['t'])} s this gives {fmt(gold, 4)} m.")

    A = abs(P["x10"]) + abs(P["x20"])
    return Scenario("coupled", "x1_at_t", P, dict(x10=0.01, x20=0.01), "num", "m", 0.02 * max(A, 1e-3), "formula", solve, prompt,
                    explain, char_time=2 * np.pi / w1, horizon=P["t"])


@question("coupled", "fast_mode_freq")
def co_fast(rng, ood):
    P, sm = _co_sample(rng)
    w = float(S.coupled_modes(P["m"], P["k"], P["kc"])[1])

    def prompt(p, r):
        return finish_prompt((CO_SETUP + "What is the angular frequency of the higher normal mode, in rad/s?").format(**p), r)

    def explain(p, gold, info):
        return ("In the higher mode the masses move in opposite directions, so each feels its wall spring plus twice the coupling spring: "
                f"w = sqrt((k + 2 kc)/m) = {fmt(gold, 4)} rad/s.")

    return Scenario("coupled", "fast_mode_freq", P, {}, "num", "rad/s", 0.0, "closed_form", lambda s: Solved([w]), prompt,
                    explain, ensemble=False)


@question("coupled", "transfer_time")
def co_transfer(rng, ood):
    P, sm = _co_sample(rng)
    P["kc"] = sig(P["k"] * rng.uniform(0.02, 0.2))
    w1, w2 = S.coupled_modes(P["m"], P["k"], P["kc"])
    T = float(np.pi / (w2 - w1))

    def prompt(p, r):
        return finish_prompt((CO_SETUP + "Mass 1 is pulled aside and released from rest while mass 2 is at rest at zero. How long until mass 1 "
                              "first comes to an almost complete stop and mass 2 has all the motion (the energy transfer time), in seconds?").format(**p), r)

    def explain(p, gold, info):
        return (f"The two modes are at {fmt(w1, 4)} and {fmt(w2, 4)} rad/s. Starting with only mass 1 moving, the motion beats between the "
                f"masses, and mass 1's envelope cos((w2 - w1) t / 2) first reaches zero at t = pi/(w2 - w1) = {fmt(gold, 4)} s.")

    return Scenario("coupled", "transfer_time", P, {}, "num", "s", 0.0, "closed_form", lambda s: Solved([T]), prompt, explain,
                    ensemble=False)


# ----------------------------------------------------------------------------
# Two stage rocket
# ----------------------------------------------------------------------------
RANGES["staged_rocket"] = dict(
    m0=(100.0, 5000.0, None, None, True), pf1=(0.5, 0.8, None, None, False), pf2=(0.5, 0.8, None, None, False),
    split=(0.15, 0.4, None, None, False), isp1=(200.0, 280.0, None, None, False), isp2=(250.0, 340.0, None, None, False),
    twr1=(1.5, 4.0, None, None, True), twr2=(0.8, 3.0, None, None, True), d=(0.2, 1.5, None, None, True),
)
ST_SETUP = ("A two stage rocket launches vertically from rest at sea level. Stage 1: {s1p} kg propellant, {s1d} kg dry mass, thrust {T1} N, Isp {isp1} s. "
            "Stage 2 (with payload): {s2p} kg propellant, {s2d} kg dry mass including payload, thrust {T2} N, Isp {isp2} s. "
            "Stage 2 ignites the instant stage 1 burns out and its dry mass drops. Body diameter {d} m, drag coefficient 0.5, "
            "exponential atmosphere (1.225 kg/m^3, scale height 8.5 km), gravity 9.80665 (6371/(6371 + h km))^2 m/s^2. ")


def _st_sample(rng):
    sm = Sampler("staged_rocket", rng, False)
    sm.plan([])
    m0 = sm("m0")
    m2 = sm("split") * m0
    m1 = m0 - m2
    P = dict(s1p=sig(sm("pf1") * m1), s2p=sig(sm("pf2") * m2))
    P["s1d"] = sig(m1 - P["s1p"])
    P["s2d"] = sig(m2 - P["s2p"])
    P.update(isp1=sm("isp1"), isp2=sm("isp2"), d=sm("d"))
    mt = P["s1p"] + P["s1d"] + P["s2p"] + P["s2d"]
    P["T1"] = sig(sm("twr1") * mt * S.G0)
    P["T2"] = sig(sm("twr2") * (P["s2p"] + P["s2d"]) * S.G0)
    return P


def simulate_staged(P):
    CdA = 0.5 * np.pi * P["d"] ** 2 / 4
    m0 = P["s1p"] + P["s1d"] + P["s2p"] + P["s2d"]
    tb1 = P["s1p"] * P["isp1"] * S.G0 / P["T1"]
    st1 = integrate(S.rocket_rhs, [[0.0, 0.0, m0]], tb1, dict(thrust=P["T1"], isp=P["isp1"], CdA=CdA), rtol=1e-10, atol=1e-8)
    h1, v1, _ = st1.final[0]
    m2 = P["s2p"] + P["s2d"]
    tb2 = P["s2p"] * P["isp2"] * S.G0 / P["T2"]
    st2 = integrate(S.rocket_rhs, [[h1, v1, m2]], tb1 + tb2, dict(thrust=P["T2"], isp=P["isp2"], CdA=CdA), t0=tb1,
                    rtol=1e-10, atol=1e-8)
    h2, v2, _ = st2.final[0]
    coast_sim = None
    h_max = h2
    if v2 > 0:
        from src.sims.core import crossings
        Tc = 3 * v2 / S.G0 + 60
        coast_sim = integrate(S.rocket_rhs, [[h2, v2, P["s2d"]]], tb1 + tb2 + Tc, dict(thrust=0.0, isp=P["isp2"], CdA=CdA),
                              t0=tb1 + tb2, rtol=1e-10, atol=1e-8)
        c = crossings(coast_sim, lambda Y: Y[:, 1, :], direction=-1)[0]
        h_max = coast_sim.at(c[0] if len(c) else coast_sim.t1)[0, 0]
    return dict(v2=v2, h2=h2, h_max=h_max, dv=S.tsiolkovsky(P["isp1"], m0, m0 - P["s1p"]) + S.tsiolkovsky(P["isp2"], m2, P["s2d"]))


def _st_scenario(qtype, P, kind, units, val, q, tail, method="numeric"):
    def prompt(p, r):
        return finish_prompt((ST_SETUP + q).format(**p), r)

    return Scenario("staged_rocket", qtype, P, {}, kind, units, 1.0 if kind == "num" else 0.0, method,
                    lambda s: Solved([val]), prompt, lambda p, g, i: tail(p, g, i), ensemble=False)


@question("staged_rocket", "ideal_dv")
def st_dv(rng, ood):
    P = _st_sample(rng)
    dv = float(simulate_staged(P)["dv"])
    return _st_scenario("ideal_dv", P, "num", "m/s", dv, "What is the total ideal delta v of the two stages, ignoring gravity and drag, in m/s?",
                        lambda p, g, i: f"Each stage contributes Isp g0 ln(m_start/m_end) for the mass it pushes. Adding both stages gives {fmt(g, 4)} m/s.",
                        method="closed_form")


@question("staged_rocket", "burnout_speed")
def st_vb(rng, ood):
    P = _st_sample(rng)
    v = float(simulate_staged(P)["v2"])
    return _st_scenario("burnout_speed", P, "num", "m/s", v, "What is the speed at second stage burnout, in m/s?",
                        lambda p, g, i: "Gravity and drag losses depend on the whole ascent, so I integrate both burns in sequence. "
                                        f"The speed at second stage burnout is {fmt(g, 4)} m/s.")


@question("staged_rocket", "max_alt")
def st_hmax(rng, ood):
    P = _st_sample(rng)
    h = float(simulate_staged(P)["h_max"])
    return _st_scenario("max_alt", P, "num", "m", h, "What peak altitude does the second stage reach, in metres?",
                        lambda p, g, i: f"I integrate both burns and then the coast until the upward speed is zero, at {fmt(g, 4)} m.")


@question("staged_rocket", "reaches_alt")
def st_reach(rng, ood):
    P = _st_sample(rng)
    h = float(simulate_staged(P)["h_max"])
    P["X"] = sig(rng.uniform(0.6, 1.4) * h)
    return _st_scenario("reaches_alt", P, "bool", "", bool(h >= P["X"]), "Does the second stage reach {X} m? Answer yes or no.",
                        lambda p, g, i: f"Integrating both burns and the coast, the peak is {fmt(h, 4)} m, " +
                        ("so it does reach the target." if g else "so it falls short."))

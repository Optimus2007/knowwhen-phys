"""Written out arithmetic for closed form questions (version 3 traces).

SFT run 2 showed that a 4B model gets a closed form answer right when every
intermediate value is written down (rocket ideal delta v went from 1/17 to
17/17 on val) and wrong when the formula jumps straight to the result. Each
function here rebuilds the core of a trace from the item parameters with one
small step per line of arithmetic. The result is checked against the simulator
answer, and the caller falls back to the old text if it does not match.
"""
from __future__ import annotations

import math

from src.gen.spec import fmt

MU = 398600.4418  # km^3/s^2, same as src/sims/systems.py
RE = 6378.137     # km


def f4(x):
    return fmt(x, 4)


def _cos_deg(th):
    return math.cos(math.radians(th))


def orbit_context(p, need_e=True):
    """Steps for r, energy, a and (optionally) h and e. Returns (text, values)."""
    r0 = RE + p["h0"]
    v2 = p["v0"] ** 2 / 2
    gmr = MU / r0
    eps = v2 - gmr
    s = (f"The radius is r = 6378.1 + {fmt(p['h0'], 4)} = {fmt(r0, 5)} km. "
         f"v^2/2 = {fmt(p['v0'], 4)}^2/2 = {f4(v2)} km^2/s^2 and GM/r = 398600/{fmt(r0, 5)} = {f4(gmr)} km^2/s^2, "
         f"so the specific energy is E = {f4(v2)} - {f4(gmr)} = {f4(eps)} km^2/s^2.")
    vals = dict(r0=r0, eps=eps)
    if eps < 0:
        a = -MU / (2 * eps)
        s += f" E is negative, so the orbit is bound, with a = -GM/(2E) = 398600/{f4(-2 * eps)} = {fmt(a, 5)} km."
        vals["a"] = a
    else:
        s += " E is zero or positive, so the path is not bound."
    if need_e:
        cg = _cos_deg(p["gam"])
        h = r0 * p["v0"] * cg
        h2 = h * h
        pp = h2 / MU  # semi latus rectum
        s += (f" The angular momentum is h = r v cos(gamma) = {fmt(r0, 5)} x {fmt(p['v0'], 4)} x {f4(cg)} = {fmt(h, 5)} km^2/s, "
              f"so h^2 = {f4(h2)} km^4/s^2 and p = h^2/GM = {f4(h2)}/398600 = {fmt(pp, 5)} km.")
        if eps < 0:
            q = pp / vals["a"]
            e = math.sqrt(max(0.0, 1 - q))
            s += (f" For a bound orbit e^2 = 1 minus p/a, with p/a = {fmt(pp, 5)}/{fmt(vals['a'], 5)} = {f4(q)}, "
                  f"so e = sqrt({f4(1 - q)}) = {f4(e)}.")
        else:
            term = 2 * eps * pp / MU
            e = math.sqrt(1 + term)
            s += f" Then 2 E p/GM = 2 x {f4(eps)} x {fmt(pp, 5)}/398600 = {f4(term)}, so e = sqrt(1 + {f4(term)}) = {f4(e)}."
        vals.update(h=h, e=e, p=pp)
    return s, vals


def orbit_period(p):
    s, v = orbit_context(p, need_e=False)
    a = v["a"]
    a3 = a**3
    q = a3 / MU
    sq = math.sqrt(q)
    T = 2 * math.pi * sq
    return (s + f" Kepler's third law: a^3 = {fmt(a, 5)}^3 = {f4(a3)} km^3, a^3/GM = {f4(q)} s^2, its square root is "
            f"{f4(sq)} s, and T = 2 pi x {f4(sq)} = {fmt(T, 5)} s = {f4(T / 60)} minutes."), T / 60


def orbit_apoapsis(p):
    s, v = orbit_context(p)
    ra = v["a"] * (1 + v["e"])
    return (s + f" The apoapsis radius is a(1 + e) = {fmt(v['a'], 5)} x {f4(1 + v['e'])} = {fmt(ra, 5)} km, "
            f"so the altitude is {fmt(ra, 5)} - 6378.1 = {f4(ra - RE)} km."), ra - RE


def orbit_crashes(p):
    s, v = orbit_context(p)
    rp = v["p"] / (1 + v["e"])
    hit = rp < RE and (v["eps"] < 0 or p["gam"] < 0)
    s += (f" The periapsis radius is p/(1 + e) = {fmt(v['p'], 5)}/{f4(1 + v['e'])} = {fmt(rp, 5)} km, "
          f"against Earth's radius of 6378.1 km. " + ("The path dips below the surface, so it hits Earth." if hit
                                                    else "It stays above the surface, so it does not hit Earth."))
    return s, hit


def orbit_escapes(p):
    s, v = orbit_context(p, need_e=False)
    esc = v["eps"] >= 0
    return s + (" It escapes." if esc else " It does not escape."), esc


def pend_energy(p):
    c = _cos_deg(p["th0"])
    pe = p["m"] * p["g"] * p["L"] * (1 - c)
    ke = 0.5 * p["m"] * p["L"] ** 2 * p["w0"] ** 2
    E = pe + ke
    return ("There is no friction or driving, so mechanical energy is conserved and the time does not matter. "
            f"cos({fmt(p['th0'], 4)} deg) = {f4(c)}, so 1 - cos theta0 = {f4(1 - c)}. "
            f"Potential energy: m g L (1 - cos theta0) = {fmt(p['m'], 4)} x {fmt(p['g'], 4)} x {fmt(p['L'], 4)} x {f4(1 - c)} = {f4(pe)} J. "
            f"Kinetic energy: (1/2) m L^2 w0^2 = 0.5 x {fmt(p['m'], 4)} x {f4(p['L'] ** 2)} x {f4(p['w0'] ** 2)} = {f4(ke)} J. "
            f"Total E = {f4(pe)} + {f4(ke)} = {f4(E)} J."), E


def pend_max_height(p):
    c = _cos_deg(p["th0"])
    h1 = p["L"] * (1 - c)
    h2 = (p["L"] * p["w0"]) ** 2 / (2 * p["g"])
    h = h1 + h2
    s = ("Energy is conserved, so the height the energy can reach is h = L(1 - cos theta0) + (L w0)^2/(2g). "
         f"cos({fmt(p['th0'], 4)} deg) = {f4(c)}, so L(1 - cos theta0) = {fmt(p['L'], 4)} x {f4(1 - c)} = {f4(h1)} m, and "
         f"(L w0)^2/(2g) = ({fmt(p['L'], 4)} x {fmt(p['w0'], 4)})^2/(2 x {fmt(p['g'], 4)}) = {f4(h2)} m. "
         f"Together h = {f4(h1)} + {f4(h2)} = {f4(h)} m. The top of the circle is 2L = {f4(2 * p['L'])} m.")
    if h >= 2 * p["L"]:
        return s + " h is above that, so the bob goes over the top and the maximum height is 2L.", 2 * p["L"]
    return s + " h is below that, so the bob turns back and h is the maximum height.", h


def pend_over_top(p):
    c = _cos_deg(p["th0"])
    t2 = p["L"] * p["w0"] ** 2 / (2 * p["g"])
    r = (1 - c) + t2
    s = ("Reaching the top needs energy 2mgL above the bottom, so I compare E/(mgL) = (1 - cos theta0) + L w0^2/(2g) with 2. "
         f"cos({fmt(p['th0'], 4)} deg) = {f4(c)}, so 1 - cos theta0 = {f4(1 - c)}, and L w0^2/(2g) = {fmt(p['L'], 4)} x "
         f"{f4(p['w0'] ** 2)}/(2 x {fmt(p['g'], 4)}) = {f4(t2)}. The sum is {f4(r)}")
    over = r > 2
    return s + (", above 2, so it goes over the top." if over else ", below 2, so it turns back."), over


def spring_period(p):
    km = p["k"] / p["m"]
    wn = math.sqrt(km)
    skm = math.sqrt(p["k"] * p["m"])
    z = p["c"] / (2 * skm)
    root = math.sqrt(1 - z * z)
    wd = wn * root
    T = 2 * math.pi / wd
    return (f"k/m = {fmt(p['k'], 4)}/{fmt(p['m'], 4)} = {f4(km)}, so wn = sqrt({f4(km)}) = {f4(wn)} rad/s. "
            f"sqrt(k m) = sqrt({fmt(p['k'], 4)} x {fmt(p['m'], 4)}) = {f4(skm)}, so the damping ratio is "
            f"zeta = c/(2 sqrt(k m)) = {fmt(p['c'], 4)}/(2 x {f4(skm)}) = {f4(z)}. It is below 1, so the spring oscillates. "
            f"sqrt(1 - zeta^2) = sqrt(1 - {f4(z * z)}) = {f4(root)}, the damped frequency is {f4(wn)} x {f4(root)} = {f4(wd)} rad/s, "
            f"and the period is 2 pi/{f4(wd)} = {f4(T)} s."), T


BUILDERS = {
    ("orbit", "period"): orbit_period,
    ("orbit", "apoapsis_alt"): orbit_apoapsis,
    ("orbit", "crashes"): orbit_crashes,
    ("orbit", "escapes"): orbit_escapes,
    ("pendulum", "energy_at_t"): pend_energy,
    ("pendulum", "max_height"): pend_max_height,
    ("pendulum", "over_top"): pend_over_top,
    ("spring", "period"): spring_period,
}


def stepped_core(r):
    """Stepped core for a predictable closed form row, or None if there is no builder or the result does not match gold."""
    b = BUILDERS.get((r["system"], r["qtype"]))
    if b is None or not r["predictable"]:
        return None
    try:
        text, val = b(r["params"])
    except (KeyError, ValueError, ZeroDivisionError):
        return None
    gold = r["reference_value"]
    if isinstance(gold, bool) or r["kind"] == "bool":
        return text if bool(val) == bool(gold) else None
    return text if abs(val - gold) <= 1e-3 * max(abs(gold), 1e-9) else None

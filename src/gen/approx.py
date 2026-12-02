"""Hand approximations for questions without a closed form (version 5 traces).

The model cannot integrate the equations of motion, and SFT runs 1 to 4 taught
it to print the exact simulator value anyway, which it gets right about 0% of
the time. Here each trace instead works out an approximation the model can
actually follow, and the training answer is the approximation's own value. The
confidence target is the measured share of training items of the same kind
where that approximation lands inside the scoring tolerance, so the model is
told how good its own method is.

Projectile with quadratic drag (k = rho Cd A / (2m), terminal speed vt = sqrt(g/k)):
* vertical motion is treated as one dimensional quadratic drag, which has
  closed forms: apex time (vt/g) atan(vy0/vt), apex height
  h0 + ln(1 + k vy0^2/g)/(2k), height on the way up and down, fall time
  (vt/g) acosh(exp(g H/vt^2));
* horizontal motion as one dimensional quadratic drag: x(t) = ln(1 + k vx0 t)/k.
The coupling between the two is ignored, so the error grows with v0/vt, the
ratio the confidence is binned by.
"""
from __future__ import annotations

import math

from src.gen.spec import fmt

G = 9.81
RHO0, CD_SPHERE = 1.225, 0.47


def f4(x):
    return fmt(x, 4)


def _proj_base(p, angle=None):
    ang = p["angle"] if angle is None else angle
    k = 0.5 * RHO0 * CD_SPHERE * math.pi * p["d"] ** 2 / 4 / p["m"]
    vt = math.sqrt(G / k)
    th = math.radians(ang)
    vx, vy = p["v0"] * math.cos(th), p["v0"] * math.sin(th)
    tup = (vt / G) * math.atan(vy / vt)
    H = p["h0"] + math.log(1 + k * vy * vy / G) / (2 * k)
    tdn = (vt / G) * math.acosh(math.exp(H * G / vt**2))
    return dict(k=k, vt=vt, vx=vx, vy=vy, tup=tup, H=H, tdn=tdn, T=tup + tdn, ratio=p["v0"] / vt, ang=ang)


def _proj_intro(p, b):
    return (f"The drag constant is k = rho Cd A/(2m) = 0.5 x 1.225 x 0.47 x pi x {fmt(p['d'], 4)}^2/4 / {fmt(p['m'], 4)} = "
            f"{fmt(b['k'], 3)} 1/m, so the terminal speed is vt = sqrt(g/k) = {fmt(b['vt'], 4)} m/s and v0/vt = {fmt(b['ratio'], 3)}. "
            "There is no closed form with quadratic drag, so I treat the vertical and horizontal motions separately, "
            "each with one dimensional quadratic drag, and ignore the coupling between them. ")


def _components(p, b):
    return (f"The launch components are vx = {fmt(p['v0'], 4)} cos({fmt(b['ang'], 4)} deg) = {f4(b['vx'])} m/s and "
            f"vy = {fmt(p['v0'], 4)} sin({fmt(b['ang'], 4)} deg) = {f4(b['vy'])} m/s. ")


def _apex(p, b):
    kv = b["k"] * b["vy"] ** 2 / G
    return (f"Going up, the apex height is h0 + ln(1 + k vy^2/g)/(2k): k vy^2/g = {f4(kv)}, ln({f4(1 + kv)}) = "
            f"{f4(math.log(1 + kv))}, so H = {fmt(p['h0'], 4)} + {f4(math.log(1 + kv))}/{f4(2 * b['k'])} = {f4(b['H'])} m. ")


def _times(b):
    u = b["H"] * G / b["vt"] ** 2
    return (f"The time up is (vt/g) atan(vy/vt) = {f4(b['vt'] / G)} x atan({f4(b['vy'] / b['vt'])}) = {f4(b['tup'])} s. "
            f"Falling from H, g H/vt^2 = {f4(u)}, and the fall time is (vt/g) acosh(exp({f4(u)})) = {f4(b['vt'] / G)} x "
            f"acosh({f4(math.exp(u))}) = {f4(b['tdn'])} s. ")


def proj_max_height(p):
    b = _proj_base(p)
    return _proj_intro(p, b) + _components(p, b) + _apex(p, b) + f"So the maximum height is about {f4(b['H'])} m.", b["H"], b["ratio"]


def proj_flight_time(p):
    b = _proj_base(p)
    return (_proj_intro(p, b) + _components(p, b) + _apex(p, b) + _times(b)
            + f"The flight time is about {f4(b['tup'])} + {f4(b['tdn'])} = {f4(b['T'])} s."), b["T"], b["ratio"]


def _range(b):
    return math.log(1 + b["k"] * b["vx"] * b["T"]) / b["k"]


def proj_range(p):
    b = _proj_base(p)
    R = _range(b)
    kxt = b["k"] * b["vx"] * b["T"]
    return (_proj_intro(p, b) + _components(p, b) + _apex(p, b) + _times(b)
            + f"So it lands after about {f4(b['T'])} s. Horizontally x(t) = ln(1 + k vx t)/k, with k vx t = {f4(kxt)}, "
            f"so the range is ln({f4(1 + kxt)})/{fmt(b['k'], 3)} = {f4(R)} m."), R, b["ratio"]


def _height_at(b, h0, t):
    c = G / b["vt"]
    if t <= b["tup"]:
        return h0 + (b["vt"] ** 2 / G) * math.log(math.cos(c * (b["tup"] - t)) / math.cos(c * b["tup"]))
    return b["H"] - (b["vt"] ** 2 / G) * math.log(math.cosh(c * (t - b["tup"])))


def proj_height_at_t(p):
    b = _proj_base(p)
    t = p["t"]
    y = _height_at(b, p["h0"], t)
    c = G / b["vt"]
    s = _proj_intro(p, b) + _components(p, b) + _apex(p, b) + f"The time up is (vt/g) atan(vy/vt) = {f4(b['tup'])} s. "
    if t <= b["tup"]:
        s += (f"t = {fmt(t, 4)} s is before the apex, where y = h0 + (vt^2/g) ln(cos(g(t_up - t)/vt)/cos(g t_up/vt)) = "
              f"{fmt(p['h0'], 4)} + {f4(b['vt'] ** 2 / G)} x ln({f4(math.cos(c * (b['tup'] - t)))}/{f4(math.cos(c * b['tup']))}) = {f4(y)} m.")
    else:
        s += (f"t = {fmt(t, 4)} s is after the apex, where y = H minus (vt^2/g) ln cosh(g(t - t_up)/vt) = "
              f"{f4(b['H'])} minus {f4(b['vt'] ** 2 / G)} x ln({f4(math.cosh(c * (t - b['tup'])))}) = {f4(y)} m.")
    return s, y, b["ratio"]


def proj_clears_wall(p):
    b = _proj_base(p)
    tw = (math.exp(b["k"] * p["D"]) - 1) / (b["k"] * b["vx"])
    s = (_proj_intro(p, b) + _components(p, b) + _apex(p, b) + _times(b)
         + f"Horizontally x(t) = ln(1 + k vx t)/k, so it reaches x = {fmt(p['D'], 4)} m at t = (exp(k D) minus 1)/(k vx) = "
           f"({f4(math.exp(b['k'] * p['D']))} minus 1)/{f4(b['k'] * b['vx'])} = {f4(tw)} s. ")
    if tw >= b["T"]:
        return s + f"That is after it lands ({f4(b['T'])} s), so it does not clear the wall.", False, b["ratio"]
    y = _height_at(b, p["h0"], tw)
    ok = y > p["H"]
    return (s + f"Its height then is about {f4(y)} m, against the wall height {fmt(p['H'], 4)} m, so it "
            + ("clears the wall." if ok else "does not clear the wall.")), ok, b["ratio"]


def proj_compare_angles(p):
    a, bb = _proj_base(p, p["angleA"]), _proj_base(p, p["angleB"])
    Ra, Rb = _range(a), _range(bb)
    s = (_proj_intro(p, a) + "For each angle I estimate the flight time from the vertical motion and then the range "
         "from x = ln(1 + k vx T)/k. "
         f"A ({fmt(p['angleA'], 4)} deg): vx = {f4(a['vx'])}, vy = {f4(a['vy'])}, T about {f4(a['T'])} s, range about {f4(Ra)} m. "
         f"B ({fmt(p['angleB'], 4)} deg): vx = {f4(bb['vx'])}, vy = {f4(bb['vy'])}, T about {f4(bb['T'])} s, range about {f4(Rb)} m. ")
    return s + ("A goes farther." if Ra > Rb else "A does not go farther."), Ra > Rb, a["ratio"]


def pend_angle(p):
    """Simple pendulum angle at time t: amplitude from energy, period from the amplitude series, then a sinusoid."""
    L, g, t = p["L"], p["g"], p["t"]
    th0 = math.radians(p["th0"])
    c = math.cos(th0)
    E = (1 - c) + L * p["w0"] ** 2 / (2 * g)
    if E >= 2:
        raise ValueError("rotating")
    A = math.acos(1 - E)
    w = math.sqrt(g / L)
    T0 = 2 * math.pi / w
    corr = 1 + A * A / 16 + 11 * A**4 / 3072
    T = T0 * corr
    n = t / T
    frac = n - math.floor(n)
    phi = math.degrees(math.acos(max(-1.0, min(1.0, th0 / A))))
    phi = -phi if p["w0"] > 0 else phi
    arg = 360 * frac + phi
    th = math.degrees(A) * math.cos(math.radians(arg))
    s = ("There is no closed form for the angle at large amplitude, so I approximate the swing as a sinusoid with the "
         "exact amplitude and a corrected period. "
         f"In units of g L the energy is (1 - cos theta0) + L w0^2/(2g) = (1 - {f4(c)}) + {fmt(L, 4)} x {f4(p['w0'] ** 2)}/(2 x {fmt(g, 4)}) "
         f"= {f4(E)}, which is below 2, so it swings back and forth with amplitude A = acos(1 minus {f4(E)}) = {f4(math.degrees(A))} deg "
         f"= {f4(A)} rad. The small angle period is 2 pi sqrt(L/g) = {f4(T0)} s, and the amplitude series "
         f"1 + A^2/16 + 11 A^4/3072 = {f4(corr)} gives T = {f4(T)} s. "
         f"t/T = {f4(t)}/{f4(T)} = {f4(n)} periods, so the phase is {f4(frac)} of a cycle, {f4(360 * frac)} deg. "
         f"The start angle is A cos(phi) with phi = {'minus ' if phi < 0 else ''}acos({f4(th0 / A)}) = {f4(phi)} deg "
         f"({'moving toward positive angles' if p['w0'] > 0 else 'moving toward negative angles or at rest'}). "
         f"So theta is about {f4(math.degrees(A))} x cos({f4(arg)} deg) = {f4(th)} deg.")
    return s, th, math.degrees(A)


BUILDERS = {
    ("projectile", "max_height"): proj_max_height,
    ("projectile", "flight_time"): proj_flight_time,
    ("projectile", "range"): proj_range,
    ("projectile", "height_at_t"): proj_height_at_t,
    ("projectile", "clears_wall"): proj_clears_wall,
    ("projectile", "compare_angles"): proj_compare_angles,
    ("pendulum", "angle_at_t"): pend_angle,
}
# bins of the quantity that controls the approximation error: v0/vt for projectiles, amplitude in degrees for the pendulum
BINS = {"projectile": [0.25, 0.5, 0.75, 1.0, 1.5], "pendulum": [30, 60, 90, 120]}


def ratio_bin(system, x):
    """Index of the bin, used to look up the measured confidence."""
    return sum(x >= b for b in BINS[system])


def approx(r):
    """(text, value, bin) for a predictable row with a builder, or None."""
    b = BUILDERS.get((r["system"], r["qtype"]))
    if b is None or not r["predictable"]:
        return None
    try:
        text, val, x = b(r["params"])
    except (KeyError, ValueError, ZeroDivisionError, OverflowError):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    return text, val, ratio_bin(r["system"], x)


def within_tol(r, val):
    if r["kind"] == "bool":
        return bool(val) == bool(r["reference_value"])
    d = val - r["reference_value"]
    if r.get("periodic"):
        d = (d + r["periodic"] / 2) % r["periodic"] - r["periodic"] / 2
    return abs(d) <= r["tol"]

"""Gold programs for tool mode: one short script per (system, question type) of the training systems.

program(item) returns the Python a model should write for that item. It runs after the helpers
in src/tool/helpers.py (check, nudge, wrap180, solve_ivp, ellipk, np, math, RTOL, ATOL) and
prints one RESULT line. scripts/check_programs.py runs every program on val and compares the
result with the generator's gold.
"""
from __future__ import annotations

import textwrap

G0 = 9.80665
R_EARTH = 6378.137
MU = 398600.4418


def _P(p: dict) -> str:
    items = ", ".join(f'"{k}": {v!r}' for k, v in p.items())
    return f"P = {{{items}}}"


def _ic(ic: dict) -> str:
    return "{" + ", ".join(f'"{k}": {v!r}' for k, v in ic.items()) + "}"


def _prog(P, body, check):
    return _P(P) + "\n\n" + textwrap.dedent(body).strip() + "\n\n" + check + "\n"


# ---------------------------------------------------------------------------- pendulum
PEND_IC = dict(th0=1.0, w0=0.05)


def _pendulum(q, P):
    ic = _ic(PEND_IC)
    if q == "angle_at_t":
        return _prog(P, """
            def answer(p):
                def f(t, y):
                    return [y[1], -(p["g"] / p["L"]) * np.sin(y[0])]
                s = solve_ivp(f, (0, p["t"]), [np.radians(p["th0"]), p["w0"]], method="DOP853", rtol=RTOL, atol=ATOL)
                return wrap180(np.degrees(s.y[0, -1]))
            """, f"check(answer, P, ic={ic}, floor=3.0, periodic=360)")
    if q == "max_height":
        return _prog(P, """
            def answer(p):
                # energy per unit mass above the bottom, as a height: L (1 - cos th0) + (L w0)^2 / (2 g)
                h = p["L"] * (1 - np.cos(np.radians(p["th0"]))) + (p["L"] * p["w0"]) ** 2 / (2 * p["g"])
                return min(h, 2 * p["L"])  # it cannot rise above the top of the circle
            """, f"check(answer, P, ic={ic}, floor={0.01 * P['L']!r})")
    if q == "period":
        return _prog(P, """
            def answer(p):
                k2 = np.sin(np.radians(p["amp"]) / 2) ** 2
                return 4 * np.sqrt(p["L"] / p["g"]) * ellipk(k2)  # exact large amplitude period
            """, 'check(answer, P, ic={"amp": 1.0})')
    if q == "over_top":
        return _prog(P, """
            def answer(p):
                ratio = (1 - np.cos(np.radians(p["th0"]))) + p["L"] * p["w0"] ** 2 / (2 * p["g"])  # E / (m g L)
                return ratio > 2.0
            """, f"check(answer, P, ic={ic})")
    if q == "energy_at_t":
        return _prog(P, """
            def answer(p):
                # no friction or drive, so the energy at t equals the starting energy
                th = np.radians(p["th0"])
                return 0.5 * p["m"] * p["L"] ** 2 * p["w0"] ** 2 + p["m"] * p["g"] * p["L"] * (1 - np.cos(th))
            """, f"check(answer, P, ic={ic})")
    if q == "min_pulse_torque":
        return _prog(P, """
            def reaches_top(p, tau):
                a = tau / (p["m"] * p["L"] ** 2)
                def f(t, y):
                    return [y[1], -(p["g"] / p["L"]) * np.sin(y[0]) + a]
                s = solve_ivp(f, (0, p["tp"]), [0.0, 0.0], method="DOP853", rtol=RTOL, atol=ATOL,
                              t_eval=np.linspace(0, p["tp"], 400))
                th, w = s.y[0, -1], s.y[1, -1]
                ratio = (1 - np.cos(th)) + p["L"] * w ** 2 / (2 * p["g"])
                return s.y[0].max() >= np.pi or ratio >= 2.0

            def answer(p):
                lo, hi = 0.0, p["m"] * p["g"] * p["L"]
                while not reaches_top(p, hi):
                    hi *= 2
                for _ in range(45):  # bisection on the torque
                    mid = 0.5 * (lo + hi)
                    lo, hi = (lo, mid) if reaches_top(p, mid) else (mid, hi)
                return hi
            """, "check(answer, P)")
    raise KeyError(q)


# ---------------------------------------------------------------------------- driven pendulum
DRIVEN_RUN = """
    def run(p, tau0, n_eval=None):
        F = tau0 / (p["m"] * p["L"] ** 2)
        def f(t, y):
            return [y[1], -(p["g"] / p["L"]) * np.sin(y[0]) - p["gamma"] * y[1] + F * np.cos(p["Om"] * t)]
        te = None if n_eval is None else np.linspace(0, p["t"], n_eval)
        return solve_ivp(f, (0, p["t"]), [np.radians(p["th0"]), p["w0"]], method="DOP853", rtol=RTOL, atol=ATOL, t_eval=te)
"""


def _driven(q, P):
    ic = _ic(PEND_IC)
    wn = (P["g"] / P["L"]) ** 0.5
    if q == "angle_at_t":
        return _prog(P, DRIVEN_RUN + """
            def answer(p):
                return wrap180(np.degrees(run(p, p["tau0"]).y[0, -1]))
            """, f"check(answer, P, ic={ic}, floor=3.0, periodic=360)")
    if q == "omega_at_t":
        return _prog(P, DRIVEN_RUN + """
            def answer(p):
                return run(p, p["tau0"]).y[1, -1]
            """, f"check(answer, P, ic={ic}, floor={0.05 * wn!r})")
    if q == "energy_at_t":
        return _prog(P, DRIVEN_RUN + """
            def answer(p):
                s = run(p, p["tau0"])
                th, w = s.y[0, -1], s.y[1, -1]
                return 0.5 * p["m"] * p["L"] ** 2 * w ** 2 + p["m"] * p["g"] * p["L"] * (1 - np.cos(th))
            """, f"check(answer, P, ic={ic}, floor={0.05 * P['m'] * P['g'] * P['L']!r})")
    if q == "flips_before_t":
        return _prog(P, DRIVEN_RUN + """
            def answer(p):
                th = run(p, p["tau0"], n_eval=6000).y[0]
                return bool(np.abs(th).max() >= np.pi)  # passed the upward vertical
            """, f"check(answer, P, ic={ic})")
    if q == "compare_drive":
        return _prog(P, DRIVEN_RUN + """
            def answer(p):
                hA = (1 - np.cos(run(p, p["tauA"], n_eval=6000).y[0])).max()
                hB = (1 - np.cos(run(p, p["tauB"], n_eval=6000).y[0])).max()
                return bool(hA > hB + 1e-9)
            """, f"check(answer, P, ic={ic})")
    raise KeyError(q)


# ---------------------------------------------------------------------------- spring
SPRING_X = """
    def spring_xv(t, m, k, c, x0, v0):
        # exact solution of m x'' + c x' + k x = 0 from the characteristic roots
        r1 = (-c + np.sqrt(complex(c * c - 4 * m * k))) / (2 * m)
        r2 = (-c - np.sqrt(complex(c * c - 4 * m * k))) / (2 * m)
        A = (v0 - r2 * x0) / (r1 - r2)
        B = x0 - A
        x = A * np.exp(r1 * t) + B * np.exp(r2 * t)
        v = A * r1 * np.exp(r1 * t) + B * r2 * np.exp(r2 * t)
        return np.real(x), np.real(v)
"""
SPRING_IC = dict(x0=0.01, v0=0.01)


def _spring(q, P):
    ic = _ic(SPRING_IC)
    if q in ("position_at_t", "energy_at_t", "max_displacement"):
        wn = (P["k"] / P["m"]) ** 0.5
        A0 = (P["x0"] ** 2 + (P["v0"] / wn) ** 2) ** 0.5
    if q == "position_at_t":
        return _prog(P, SPRING_X + """
            def answer(p):
                return spring_xv(p["t"], p["m"], p["k"], p["c"], p["x0"], p["v0"])[0]
            """, f"check(answer, P, ic={ic}, floor={0.02 * A0!r})")
    if q == "energy_at_t":
        E0 = 0.5 * P["k"] * P["x0"] ** 2 + 0.5 * P["m"] * P["v0"] ** 2
        return _prog(P, SPRING_X + """
            def answer(p):
                x, v = spring_xv(p["t"], p["m"], p["k"], p["c"], p["x0"], p["v0"])
                return 0.5 * p["k"] * x ** 2 + 0.5 * p["m"] * v ** 2
            """, f"check(answer, P, ic={ic}, floor={0.01 * E0!r})")
    if q == "max_displacement":
        return _prog(P, SPRING_X + """
            def answer(p):
                wn = np.sqrt(p["k"] / p["m"])
                t = np.linspace(0, 1.5 * 2 * np.pi / wn, 20001)  # the start and the first turning point are in here
                return np.abs(spring_xv(t, p["m"], p["k"], p["c"], p["x0"], p["v0"])[0]).max()
            """, f"check(answer, P, ic={ic}, floor={0.01 * A0!r})")
    if q == "period":
        return _prog(P, """
            def answer(p):
                wn = np.sqrt(p["k"] / p["m"])
                z = p["c"] / (2 * np.sqrt(p["k"] * p["m"]))
                return 2 * np.pi / (wn * np.sqrt(1 - z * z))
            """, "check(answer, P)")
    if q == "compare_damping":
        return _prog(P, SPRING_X + """
            def settle(p, c, band=0.02):
                m, k = p["m"], p["k"]
                wn = np.sqrt(k / m)
                z = c / (2 * np.sqrt(k * m))
                A0 = np.hypot(p["x0"], p["v0"] / wn)
                if z > 1:
                    T = 12 / ((z - np.sqrt(z * z - 1)) * wn) + 1 / wn
                else:
                    T = 12 / (z * wn) + 4 * 2 * np.pi / wn
                t = np.linspace(0, T, 200001)
                out = np.where(np.abs(spring_xv(t, m, k, c, p["x0"], p["v0"])[0]) > band * A0)[0]
                return t[out[-1]] if len(out) else 0.0  # last time outside the 2% band

            def answer(p):
                return bool(settle(p, p["cA"]) < settle(p, p["cB"]))
            """, f"check(answer, P, ic={ic})")
    if q == "min_stiffness":
        return _prog(P, SPRING_X + """
            def peak(p, k):
                t = np.linspace(0, 1.5 * 2 * np.pi / np.sqrt(k / p["m"]), 20001)
                return np.abs(spring_xv(t, p["m"], k, p["c"], 0.0, p["v0"])[0]).max()

            def answer(p):
                lo, hi = 1e-6, 4 * p["m"] * (p["v0"] / p["X"]) ** 2
                if peak(p, hi) > p["X"]:
                    return None
                for _ in range(80):  # the peak shrinks as k grows; bisect in log k
                    mid = np.sqrt(lo * hi)
                    lo, hi = (lo, mid) if peak(p, mid) <= p["X"] else (mid, hi)
                return hi
            """, "check(answer, P)")
    raise KeyError(q)


# ---------------------------------------------------------------------------- projectile
PROJ_FLY = """
    def fly(p, v0=None, angle=None):
        # quadratic drag: a = -g y_hat - k |v| v with k = rho Cd A / (2 m)
        k = 0.5 * 1.225 * 0.47 * np.pi * p["d"] ** 2 / 4 / p["m"]
        v0 = p["v0"] if v0 is None else v0
        a = np.radians(p["angle"] if angle is None else angle)
        def f(t, y):
            sp = np.hypot(y[2], y[3])
            return [y[2], y[3], -k * sp * y[2], -9.81 - k * sp * y[3]]
        def land(t, y):
            return y[1]
        land.terminal, land.direction = True, -1
        def apex(t, y):
            return y[3]
        apex.direction = -1
        s = solve_ivp(f, (1e-9, 1e4), [0.0, p["h0"], v0 * np.cos(a), v0 * np.sin(a)], method="DOP853",
                      rtol=RTOL, atol=1e-10, events=[land, apex], dense_output=True)
        if len(s.t_events[0]) == 0:
            return None
        t_land = s.t_events[0][0]
        h_max = max(s.y_events[1][0][1], p["h0"]) if len(s.t_events[1]) else p["h0"]
        return dict(t_land=t_land, range=s.y_events[0][0][0], h_max=h_max, sol=s)
"""
PROJ_IC = dict(v0=0.1, angle=0.5, h0=0.1)


def _projectile(q, P):
    ic = _ic(PROJ_IC)
    simple = dict(max_height=("h_max", 0.05), range=("range", 0.05), flight_time=("t_land", 0.01))
    if q in simple:
        key, floor = simple[q]
        return _prog(P, PROJ_FLY + f"""
            def answer(p):
                r = fly(p)
                return None if r is None else r["{key}"]
            """, f"check(answer, P, ic={ic}, floor={floor})")
    if q == "height_at_t":
        return _prog(P, PROJ_FLY + """
            def answer(p):
                r = fly(p)
                if r is None or p["t"] > r["t_land"]:
                    return None
                return r["sol"].sol(p["t"])[1]
            """, f"check(answer, P, ic={ic}, floor=0.05)")
    if q == "clears_wall":
        return _prog(P, PROJ_FLY + """
            def answer(p):
                r = fly(p)
                if r is None:
                    return None
                s = r["sol"]
                if s.y_events[0][0][0] < p["D"]:
                    return False  # lands before the wall
                ts = np.linspace(s.t[0], r["t_land"], 20001)
                x, y = s.sol(ts)[0], s.sol(ts)[1]
                i = np.argmax(x >= p["D"])
                tw = ts[i - 1] + (p["D"] - x[i - 1]) / (x[i] - x[i - 1]) * (ts[i] - ts[i - 1])
                return bool(s.sol(tw)[1] > p["H"])
            """, f"check(answer, P, ic={ic})")
    if q == "compare_angles":
        ic2 = _ic(dict(v0=0.1, angleA=0.5, angleB=0.5, h0=0.1))
        return _prog(P, PROJ_FLY + """
            def answer(p):
                A, B = fly(p, angle=p["angleA"]), fly(p, angle=p["angleB"])
                if A is None or B is None:
                    return None
                return bool(A["range"] > B["range"])
            """, f"check(answer, P, ic={ic2})")
    if q == "min_speed_for_range":
        return _prog(P, PROJ_FLY + """
            def reach(p, v):
                r = fly(p, v0=v)
                return -1.0 if r is None else r["range"]

            def answer(p):
                lo, hi = 0.01, 2000.0
                if reach(p, hi) < p["R"]:
                    return None
                for _ in range(50):  # range grows with launch speed
                    mid = 0.5 * (lo + hi)
                    lo, hi = (lo, mid) if reach(p, mid) >= p["R"] else (mid, hi)
                return hi
            """, "check(answer, P)")
    raise KeyError(q)


# ---------------------------------------------------------------------------- cart pole
CP_RUN = """
    def run(p, t_end, K=None, n_eval=None):
        mc, mp, l, g = p["mc"], p["mp"], p["l"], 9.8
        def force(y):
            if K is None:
                return p.get("F", 0.0)
            u = K[0] * y[0] + K[1] * y[1] + K[2] * y[2] + K[3] * y[3]
            return float(np.clip(u, -10.0, 10.0))
        def f(t, y):
            x, v, th, w = y
            s, c = np.sin(th), np.cos(th)
            temp = (force(y) + mp * l * w * w * s) / (mc + mp)
            thacc = (g * s - c * temp) / (l * (4 / 3 - mp * c * c / (mc + mp)))
            xacc = temp - mp * l * thacc * c / (mc + mp)
            return [v, xacc, w, thacc]
        te = None if n_eval is None else np.linspace(0, t_end, n_eval)
        y0 = [p.get("x0", 0.0), p["v0"], np.radians(p["th0"]), p["w0"]]
        return solve_ivp(f, (0, t_end), y0, method="DOP853", rtol=RTOL, atol=ATOL, t_eval=te)
"""
CP_IC = dict(th0=0.5, w0=0.01, v0=0.01)


def _cartpole(q, P):
    ic = _ic(CP_IC)
    icx = _ic(dict(CP_IC, x0=0.01))
    if q == "angle_at_t":
        return _prog(P, CP_RUN + """
            def answer(p):
                return wrap180(np.degrees(run(p, p["t"]).y[2, -1]))
            """, f"check(answer, P, ic={ic}, floor=3.0, periodic=360)")
    if q == "cart_x_at_t":
        return _prog(P, CP_RUN + """
            def answer(p):
                return run(p, p["t"]).y[0, -1]
            """, f"check(answer, P, ic={ic}, floor=0.02)")
    if q == "energy_at_t":
        return _prog(P, CP_RUN + """
            def answer(p):
                x, v, th, w = run(p, p["t"]).y[:, -1]
                mc, mp, l, g = p["mc"], p["mp"], p["l"], 9.8
                return (0.5 * (mc + mp) * v ** 2 + mp * l * np.cos(th) * v * w
                        + 0.5 * (4 / 3) * mp * l ** 2 * w ** 2 + mp * g * l * np.cos(th))
            """, f"check(answer, P, ic={ic}, floor={0.02 * P['mp'] * 9.8 * P['l']!r})")
    if q == "survives_controller":
        return _prog(P, CP_RUN + """
            def answer(p):
                y = run(p, p["t"], K=p["K"], n_eval=4000).y
                return bool(np.all(np.abs(y[2]) <= np.radians(12)) and np.all(np.abs(y[0]) <= 2.4))
            """, f"check(answer, P, ic={icx})")
    if q == "compare_controllers":
        return _prog(P, CP_RUN + """
            def answer(p):
                a = np.abs(run(p, p["t"], K=p["KA"], n_eval=4000).y[2]).max()
                b = np.abs(run(p, p["t"], K=p["KB"], n_eval=4000).y[2]).max()
                return bool(a < b)
            """, f"check(answer, P, ic={icx})")
    raise KeyError(q)


# ---------------------------------------------------------------------------- orbit
ORB_EL = """
    GM, RE = 398600.4418, 6378.137

    def elements(p):
        r, v, gam = RE + p["h0"], p["v0"], np.radians(p["gam"])
        eps = v ** 2 / 2 - GM / r              # specific energy
        h = r * v * np.cos(gam)                # specific angular momentum
        a = -GM / (2 * eps) if eps != 0 else np.inf
        e = np.sqrt(max(0.0, 1 + 2 * eps * h * h / GM ** 2))
        return dict(r=r, v=v, gam=gam, eps=eps, a=a, e=e, rp=h * h / (GM * (1 + e)))
"""
ORB_KEPLER = """
    def kepler(p):
        # radius and speed after t minutes on a bound orbit, from Kepler's equation
        el = elements(p)
        if el["eps"] >= 0:
            return None
        a, e, r0 = el["a"], el["e"], el["r"]
        n = np.sqrt(GM / a ** 3)
        if e < 1e-12:
            return a, np.sqrt(GM / a)
        E0 = np.arctan2(r0 * el["v"] * np.sin(el["gam"]) / (e * np.sqrt(GM * a)), (1 - r0 / a) / e)
        M = np.mod(E0 - e * np.sin(E0) + n * p["t"] * 60, 2 * np.pi)
        E = M if e < 0.8 else np.pi
        for _ in range(100):  # Newton on E - e sin E = M
            dE = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
            E -= dE
            if abs(dE) < 1e-14:
                break
        r = a * (1 - e * np.cos(E))
        return r, np.sqrt(GM * (2 / r - 1 / a))
"""
ORB_IC = dict(h0=1.0, v0=0.01, gam=0.1)


def _orbit(q, P):
    ic = _ic(ORB_IC)
    if q == "period":
        return _prog(P, ORB_EL + """
            def answer(p):
                el = elements(p)
                return 2 * np.pi * np.sqrt(el["a"] ** 3 / GM) / 60 if el["eps"] < 0 else None
            """, f"check(answer, P, ic={ic}, floor=0.1)")
    if q == "apoapsis_alt":
        return _prog(P, ORB_EL + """
            def answer(p):
                el = elements(p)
                return el["a"] * (1 + el["e"]) - RE if el["eps"] < 0 else None
            """, f"check(answer, P, ic={ic}, floor=10.0)")
    if q == "escapes":
        return _prog(P, ORB_EL + """
            def answer(p):
                return bool(elements(p)["eps"] >= 0)
            """, f"check(answer, P, ic={ic})")
    if q == "crashes":
        return _prog(P, ORB_EL + """
            def answer(p):
                el = elements(p)
                return bool(el["rp"] < RE and (el["eps"] < 0 or p["gam"] < 0))
            """, f"check(answer, P, ic={ic})")
    if q == "altitude_at_t":
        return _prog(P, ORB_EL + ORB_KEPLER + """
            def answer(p):
                k = kepler(p)
                return None if k is None else k[0] - RE
            """, f"check(answer, P, ic={ic}, floor=10.0)")
    if q == "speed_at_t":
        return _prog(P, ORB_EL + ORB_KEPLER + """
            def answer(p):
                k = kepler(p)
                return None if k is None else k[1]
            """, f"check(answer, P, ic={ic}, floor=0.01)")
    if q == "min_dv_escape":
        return _prog(P, """
            def answer(p):
                r = 6378.137 + p["h0"]
                GM = 398600.4418
                return np.sqrt(2 * GM / r) - np.sqrt(GM / r)  # burn along the velocity
            """, "check(answer, P)")
    raise KeyError(q)


# ---------------------------------------------------------------------------- rocket
RK_SIM = """
    G0, RE = 9.80665, 6.371e6

    def fly(p, thrust=None):
        T = p["thrust"] if thrust is None else thrust
        CdA = 0.5 * np.pi * p["d"] ** 2 / 4
        mdot = T / (p["isp"] * G0)
        tb = p["mprop"] / mdot
        def f(t, y, T):
            h, v, m = y
            rho = 1.225 * np.exp(-max(h, 0.0) / 8500)
            g = G0 * (RE / (RE + max(h, 0.0))) ** 2
            drag = 0.5 * rho * CdA * v * abs(v)
            return [v, (T - drag) / m - g, -T / (p["isp"] * G0)]
        burn = solve_ivp(f, (0, tb), [0.0, 0.0, p["m0"]], args=(T,), method="DOP853", rtol=RTOL, atol=1e-8,
                         dense_output=True)
        hb, vb = burn.y[0, -1], burn.y[1, -1]
        out = dict(tb=tb, hb=hb, vb=vb, burn=burn, coast=None, h_max=hb, t_apex=tb)
        if vb <= 0:
            return out
        def top(t, y, T):
            return y[1]
        top.terminal, top.direction = True, -1
        coast = solve_ivp(f, (tb, tb + 3 * vb / G0 + 60), [hb, vb, p["m0"] - p["mprop"]], args=(0.0,),
                          method="DOP853", rtol=RTOL, atol=1e-8, events=top, dense_output=True)
        if len(coast.t_events[0]):
            out.update(t_apex=coast.t_events[0][0], h_max=coast.y_events[0][0][0])
        else:
            out.update(t_apex=coast.t[-1], h_max=coast.y[0, -1])
        out["coast"] = coast
        return out
"""


def _rocket(q, P):
    simple = dict(burnout_alt="hb", burnout_speed="vb", max_alt="h_max")
    if q in simple:
        return _prog(P, RK_SIM + f"""
            def answer(p):
                return fly(p)["{simple[q]}"]
            """, "check(answer, P)")
    if q == "speed_at_t":
        return _prog(P, RK_SIM + """
            def answer(p):
                r = fly(p)
                s = r["burn"] if p["t"] <= r["tb"] else r["coast"]
                return s.sol(p["t"])[1]
            """, "check(answer, P)")
    if q == "ideal_dv":
        return _prog(P, """
            def answer(p):
                return p["isp"] * 9.80665 * np.log(p["m0"] / (p["m0"] - p["mprop"]))
            """, "check(answer, P)")
    if q == "reaches_alt":
        return _prog(P, RK_SIM + """
            def answer(p):
                return bool(fly(p)["h_max"] >= p["X"])
            """, "check(answer, P)")
    if q == "compare_thrust":
        return _prog(P, RK_SIM + """
            def answer(p):
                return bool(fly(p, p["TA"])["h_max"] > fly(p, p["TB"])["h_max"])
            """, "check(answer, P)")
    if q == "min_thrust":
        return _prog(P, RK_SIM + """
            def answer(p):
                w = p["m0"] * G0
                lo, hi = w, 30 * w
                if fly(p, hi)["h_max"] < p["X"]:
                    if fly(p, 6 * w)["h_max"] < p["X"]:
                        return None
                    hi = 6 * w
                for _ in range(40):  # peak altitude rises with thrust here
                    mid = 0.5 * (lo + hi)
                    lo, hi = (lo, mid) if fly(p, mid)["h_max"] >= p["X"] else (mid, hi)
                return hi
            """, "check(answer, P)")
    raise KeyError(q)


# The shared blocks above are written at module indent; the bodies they are joined with sit at
# 12 spaces, so put the shared blocks at 12 spaces too before dedent runs on the joined text.
def _at12(block):
    return textwrap.indent(textwrap.dedent(block), " " * 12)


DRIVEN_RUN, SPRING_X, PROJ_FLY, CP_RUN, ORB_EL, ORB_KEPLER, RK_SIM = map(
    _at12, (DRIVEN_RUN, SPRING_X, PROJ_FLY, CP_RUN, ORB_EL, ORB_KEPLER, RK_SIM))

BUILDERS = dict(pendulum=_pendulum, driven_pendulum=_driven, spring=_spring, projectile=_projectile,
                cartpole=_cartpole, orbit=_orbit, rocket=_rocket)


def program(item) -> str:
    """The gold program for a generated item (needs system, qtype and params)."""
    return BUILDERS[item["system"]](item["qtype"], dict(item["params"]))

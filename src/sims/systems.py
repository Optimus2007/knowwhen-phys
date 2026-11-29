"""Equations of motion, energies and closed form results.

Every rhs works on a batch: Y has shape (N, d) and parameters are scalars or
arrays of shape (N,). Units are SI unless stated otherwise.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ellipk

G0 = 9.80665          # standard gravity used for Isp, m/s^2
G_EARTH = 9.81        # surface gravity used in the mechanics problems
MU_EARTH = 398600.4418  # km^3/s^2
R_EARTH = 6378.137      # km
RHO0 = 1.225            # sea level air density, kg/m^3
H_SCALE = 8500.0        # atmosphere scale height, m
R_EARTH_M = 6.371e6     # m, for gravity falloff in the rocket problems


def _p(p, k, default=0.0):
    return p.get(k, default)


# Pendulum (simple, damped, driven). State: theta (rad, 0 = hanging down), omega.
def pendulum_rhs(t, Y, p):
    th, w = Y[:, 0], Y[:, 1]
    acc = (-(p["g"] / p["L"]) * np.sin(th) - _p(p, "gamma") * w
           + _p(p, "F") * np.cos(_p(p, "Om") * t) + _p(p, "a_const"))
    return np.stack([w, acc], axis=1)


def pendulum_energy(th, w, m, L, g):
    return 0.5 * m * L**2 * w**2 + m * g * L * (1.0 - np.cos(th))


def pendulum_period(L, g, amp_rad):
    """Exact period for release from rest at amplitude amp_rad."""
    k2 = np.sin(np.asarray(amp_rad) / 2.0) ** 2
    return 4.0 * np.sqrt(L / g) * ellipk(k2)


# Mass spring damper: m x'' + c x' + k x = 0. Closed form for all damping regimes.
def spring_rhs(t, Y, p):
    x, v = Y[:, 0], Y[:, 1]
    return np.stack([v, -(p["k"] * x + p["c"] * v) / p["m"]], axis=1)


def spring_xv(t, m, k, c, x0, v0):
    t = np.asarray(t, dtype=float)
    wn = np.sqrt(k / m)
    zeta = c / (2.0 * np.sqrt(k * m))
    if abs(zeta - 1.0) < 1e-9:
        a = -wn
        x = (x0 + (v0 - a * x0) * t) * np.exp(a * t)
        v = ((v0 - a * x0) + a * (x0 + (v0 - a * x0) * t)) * np.exp(a * t)
        return x, v
    disc = complex(c * c - 4.0 * m * k)
    r1 = (-c + np.sqrt(disc)) / (2.0 * m)
    r2 = (-c - np.sqrt(disc)) / (2.0 * m)
    A = (v0 - r2 * x0) / (r1 - r2)
    B = x0 - A
    x = A * np.exp(r1 * t) + B * np.exp(r2 * t)
    v = A * r1 * np.exp(r1 * t) + B * r2 * np.exp(r2 * t)
    return np.real(x), np.real(v)


# Projectile with quadratic drag. State: x, y, vx, vy.
def projectile_rhs(t, Y, p):
    vx, vy = Y[:, 2], Y[:, 3]
    sp = np.sqrt(vx * vx + vy * vy)
    kd = p["kdrag"]
    return np.stack([vx, vy, -kd * sp * vx, -p["g"] - kd * sp * vy], axis=1)


# Cart pole, the Gymnasium CartPole equations (Florian 2005) in continuous time.
# State: x, x_dot, theta (0 = upright, positive tilts toward +x), theta_dot.
# l is the half length of the pole, as in Gymnasium.
def cartpole_force(Y, p):
    x, v, th, w = Y[:, 0], Y[:, 1], Y[:, 2], Y[:, 3]
    fb = _p(p, "kx") * x + _p(p, "kv") * v + _p(p, "kth") * th + _p(p, "kw") * w
    fmax = _p(p, "Fmax", 10.0)
    return _p(p, "F") + np.clip(fb, -fmax, fmax)


def cartpole_rhs(t, Y, p):
    v, th, w = Y[:, 1], Y[:, 2], Y[:, 3]
    mc, mp, l, g = p["mc"], p["mp"], p["l"], p["g"]
    force = cartpole_force(Y, p)
    total = mc + mp
    s, c = np.sin(th), np.cos(th)
    temp = (force + mp * l * w * w * s) / total
    thacc = (g * s - c * temp) / (l * (4.0 / 3.0 - mp * c * c / total))
    xacc = temp - mp * l * thacc * c / total
    return np.stack([v, xacc, w, thacc], axis=1)


def cartpole_energy(x, v, th, w, mc, mp, l, g):
    return (0.5 * (mc + mp) * v**2 + mp * l * np.cos(th) * v * w
            + 0.5 * (4.0 / 3.0) * mp * l**2 * w**2 + mp * g * l * np.cos(th))


def cartpole_lqr(mc, mp, l, g, q=(1.0, 1.0, 10.0, 1.0), r=0.1):
    """LQR gains for u = kx x + kv v + kth th + kw w around upright."""
    from scipy.linalg import solve_continuous_are
    total = mc + mp
    den = l * (4.0 / 3.0 - mp / total)
    # linearised: thacc = (g th - u/total) / den, xacc = u/total - mp l thacc / total
    a_th = g / den
    b_th = -1.0 / (total * den)
    A = np.array([[0, 1, 0, 0],
                  [0, 0, -mp * l * a_th / total, 0],
                  [0, 0, 0, 1],
                  [0, 0, a_th, 0]], dtype=float)
    B = np.array([[0], [1.0 / total - mp * l * b_th / total], [0], [b_th]])
    P = solve_continuous_are(A, B, np.diag(q), np.array([[r]]))
    K = np.linalg.solve(np.array([[r]]), B.T @ P)
    return -K.ravel()


# Two body problem (point mass around Earth), planar, km and s.
def twobody_rhs(t, Y, p):
    x, y, vx, vy = Y[:, 0], Y[:, 1], Y[:, 2], Y[:, 3]
    r3 = (x * x + y * y) ** 1.5
    mu = p["mu"]
    return np.stack([vx, vy, -mu * x / r3, -mu * y / r3], axis=1)


def orbit_elements(r0, v0, gamma, mu=MU_EARTH):
    """Elements from radius r0 (km), speed v0 (km/s), flight path angle gamma (rad)."""
    eps = 0.5 * v0**2 - mu / r0
    h = r0 * v0 * np.cos(gamma)
    a = -mu / (2.0 * eps) if eps != 0 else np.inf
    e = np.sqrt(max(0.0, 1.0 + 2.0 * eps * h * h / mu**2))
    rp = h * h / (mu * (1.0 + e))
    return dict(eps=eps, h=h, a=a, e=e, rp=rp)


def kepler_radius(r0, v0, gamma, t, mu=MU_EARTH):
    """Radius and speed after time t on a bound orbit (closed form via Kepler's equation)."""
    el = orbit_elements(r0, v0, gamma, mu)
    a, e = el["a"], el["e"]
    if el["eps"] >= 0:
        raise ValueError("orbit is not bound")
    n = np.sqrt(mu / a**3)
    if e < 1e-12:
        return a, np.sqrt(mu / a)
    rdotv = r0 * v0 * np.sin(gamma)
    cosE0 = (1.0 - r0 / a) / e
    sinE0 = rdotv / (e * np.sqrt(mu * a))
    E0 = np.arctan2(sinE0, cosE0)
    M = (E0 - e * np.sin(E0)) + n * t
    M = np.mod(M, 2.0 * np.pi)
    E = M if e < 0.8 else np.pi
    for _ in range(100):
        dE = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        E -= dE
        if abs(dE) < 1e-14:
            break
    r = a * (1.0 - e * np.cos(E))
    return r, np.sqrt(mu * (2.0 / r - 1.0 / a))


# 1D rocket ascent with mass loss, gravity falloff and drag. State: h (m), v (m/s), m (kg).
def air_density(h):
    return RHO0 * np.exp(-np.maximum(h, 0.0) / H_SCALE)


def gravity(h):
    return G0 * (R_EARTH_M / (R_EARTH_M + np.maximum(h, 0.0))) ** 2


def rocket_rhs(t, Y, p):
    h, v, m = Y[:, 0], Y[:, 1], Y[:, 2]
    thrust = p["thrust"]
    drag = 0.5 * air_density(h) * p["CdA"] * v * np.abs(v)
    mdot = thrust / (p["isp"] * G0)
    return np.stack([v, (thrust - drag) / m - gravity(h), -mdot * np.ones_like(m)], axis=1)


def tsiolkovsky(isp, m0, mf):
    return isp * G0 * np.log(m0 / mf)


# Double pendulum with point masses. State: th1, th2 (from downward vertical), w1, w2.
def double_pendulum_rhs(t, Y, p):
    t1, t2, w1, w2 = Y[:, 0], Y[:, 1], Y[:, 2], Y[:, 3]
    m1, m2, L1, L2, g = p["m1"], p["m2"], p["L1"], p["L2"], p["g"]
    d = t1 - t2
    den = 2 * m1 + m2 - m2 * np.cos(2 * t1 - 2 * t2)
    a1 = (-g * (2 * m1 + m2) * np.sin(t1) - m2 * g * np.sin(t1 - 2 * t2)
          - 2 * np.sin(d) * m2 * (w2 * w2 * L2 + w1 * w1 * L1 * np.cos(d))) / (L1 * den)
    a2 = (2 * np.sin(d) * (w1 * w1 * L1 * (m1 + m2) + g * (m1 + m2) * np.cos(t1)
                           + w2 * w2 * L2 * m2 * np.cos(d))) / (L2 * den)
    return np.stack([w1, w2, a1, a2], axis=1)


def double_pendulum_energy(t1, t2, w1, w2, m1, m2, L1, L2, g):
    ke = 0.5 * (m1 + m2) * L1**2 * w1**2 + 0.5 * m2 * L2**2 * w2**2 + m2 * L1 * L2 * w1 * w2 * np.cos(t1 - t2)
    pe = -(m1 + m2) * g * L1 * np.cos(t1) - m2 * g * L2 * np.cos(t2)
    return ke + pe


# Acrobot, the Gymnasium "book" dynamics, without the velocity clipping of the env.
ACRO = dict(m1=1.0, m2=1.0, l1=1.0, lc1=0.5, lc2=0.5, I1=1.0, I2=1.0, g=9.8)


def acrobot_rhs(t, Y, p):
    th1, th2, w1, w2 = Y[:, 0], Y[:, 1], Y[:, 2], Y[:, 3]
    c = ACRO
    m1, m2, l1, lc1, lc2, I1, I2, g = (c[k] for k in ("m1", "m2", "l1", "lc1", "lc2", "I1", "I2", "g"))
    a = _p(p, "torque")
    d1 = m1 * lc1**2 + m2 * (l1**2 + lc2**2 + 2 * l1 * lc2 * np.cos(th2)) + I1 + I2
    d2 = m2 * (lc2**2 + l1 * lc2 * np.cos(th2)) + I2
    phi2 = m2 * lc2 * g * np.cos(th1 + th2 - np.pi / 2.0)
    phi1 = (-m2 * l1 * lc2 * w2**2 * np.sin(th2) - 2 * m2 * l1 * lc2 * w2 * w1 * np.sin(th2)
            + (m1 * lc1 + m2 * l1) * g * np.cos(th1 - np.pi / 2) + phi2)
    dd2 = (a + d2 / d1 * phi1 - m2 * l1 * lc2 * w1**2 * np.sin(th2) - phi2) / (m2 * lc2**2 + I2 - d2**2 / d1)
    dd1 = -(d2 * dd2 + phi1) / d1
    return np.stack([w1, w2, dd1, dd2], axis=1)


def acrobot_energy(th1, th2, w1, w2):
    c = ACRO
    m1, m2, l1, lc1, lc2, I1, I2, g = (c[k] for k in ("m1", "m2", "l1", "lc1", "lc2", "I1", "I2", "g"))
    d11 = m1 * lc1**2 + m2 * (l1**2 + lc2**2 + 2 * l1 * lc2 * np.cos(th2)) + I1 + I2
    d12 = m2 * (lc2**2 + l1 * lc2 * np.cos(th2)) + I2
    d22 = m2 * lc2**2 + I2
    ke = 0.5 * d11 * w1**2 + d12 * w1 * w2 + 0.5 * d22 * w2**2
    pe = -(m1 * lc1 + m2 * l1) * g * np.cos(th1) - m2 * lc2 * g * np.cos(th1 + th2)
    return ke + pe


def acrobot_tip_height(th1, th2):
    return -np.cos(th1) - np.cos(th1 + th2)


# Planar circular restricted three body problem, rotating frame, normalised units.
MU_EM = 0.01215


def cr3bp_rhs(t, Y, p):
    x, y, vx, vy = Y[:, 0], Y[:, 1], Y[:, 2], Y[:, 3]
    mu = p["mu"]
    r1 = np.sqrt((x + mu) ** 2 + y * y)
    r2 = np.sqrt((x - 1 + mu) ** 2 + y * y)
    ax = 2 * vy + x - (1 - mu) * (x + mu) / r1**3 - mu * (x - 1 + mu) / r2**3
    ay = -2 * vx + y - (1 - mu) * y / r1**3 - mu * y / r2**3
    return np.stack([vx, vy, ax, ay], axis=1)


def jacobi_constant(x, y, vx, vy, mu):
    r1 = np.sqrt((x + mu) ** 2 + y * y)
    r2 = np.sqrt((x - 1 + mu) ** 2 + y * y)
    return x * x + y * y + 2 * (1 - mu) / r1 + 2 * mu / r2 - (vx * vx + vy * vy)


# Two equal masses between two walls: wall, k, m1, kc, m2, k, wall.
def coupled_rhs(t, Y, p):
    x1, x2, v1, v2 = Y[:, 0], Y[:, 1], Y[:, 2], Y[:, 3]
    m, k, kc = p["m"], p["k"], p["kc"]
    return np.stack([v1, v2, (-k * x1 - kc * (x1 - x2)) / m, (-k * x2 - kc * (x2 - x1)) / m], axis=1)


def coupled_modes(m, k, kc):
    return np.sqrt(k / m), np.sqrt((k + 2 * kc) / m)


def coupled_x1(t, m, k, kc, x10, x20):
    """Closed form for release from rest."""
    w1, w2 = coupled_modes(m, k, kc)
    s, d = (x10 + x20) / 2.0, (x10 - x20) / 2.0
    return s * np.cos(w1 * t) + d * np.cos(w2 * t)

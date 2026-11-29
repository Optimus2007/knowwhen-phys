"""Shared integration helpers.

All simulators integrate a batch of N copies of the same system in one
solve_ivp call. A right hand side has the signature f(t, Y, p) where Y has
shape (N, d) and each value in p is a scalar or an array of shape (N,).
Integrating copies together keeps the ensemble used for the predictability
label cheap.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

RTOL = 1e-10
ATOL = 1e-12
METHOD = "RK45"


class Traj:
    """Dense batched trajectory. at(t) returns (N, d) or (N, d, len(t))."""

    def __init__(self, sol, n, d):
        self.sol, self.n, self.d = sol, n, d
        self.t0, self.t1 = float(sol.t[0]), float(sol.t[-1])
        self.nfev = sol.nfev

    def at(self, t):
        y = self.sol.sol(t)
        if np.ndim(t) == 0:
            return y.reshape(self.n, self.d)
        return y.reshape(self.n, self.d, -1)

    @property
    def final(self):
        return self.at(self.t1)


def integrate(f, Y0, t_end, p, t0=0.0, rtol=RTOL, atol=ATOL, method=METHOD, max_step=np.inf):
    Y0 = np.atleast_2d(np.asarray(Y0, dtype=float))
    n, d = Y0.shape

    def rhs(t, y):
        return np.asarray(f(t, y.reshape(n, d), p)).reshape(-1)

    sol = solve_ivp(rhs, (t0, t_end), Y0.reshape(-1), method=method, rtol=rtol,
                    atol=atol, dense_output=True, max_step=max_step)
    if not sol.success:
        raise RuntimeError(f"integration failed: {sol.message}")
    return Traj(sol, n, d)


def crossings(traj, g, t0=None, t1=None, n_grid=4000, direction=0):
    """Times where g(states) changes sign, per copy.

    g maps an (N, d, T) array to (N, T). direction=+1 keeps upward crossings,
    -1 keeps downward ones, 0 keeps both. Returns a list of arrays.
    """
    t0 = traj.t0 if t0 is None else t0
    t1 = traj.t1 if t1 is None else t1
    ts = np.linspace(t0, t1, n_grid)
    vals = g(traj.at(ts))
    out = []
    for i in range(traj.n):
        v = vals[i]
        s = v >= 0
        idx = np.where(s[:-1] != s[1:])[0]
        roots = []
        for j in idx:
            if direction > 0 and not v[j + 1] > v[j]:
                continue
            if direction < 0 and not v[j + 1] < v[j]:
                continue

            def h(t, i=i):
                return g(traj.at(np.array([t])))[i, 0]

            roots.append(brentq(h, ts[j], ts[j + 1], xtol=1e-12, rtol=1e-12))
        out.append(np.array(roots))
    return out


def wrap_deg(a):
    """Wrap degrees to (-180, 180]."""
    w = (np.asarray(a) + 180.0) % 360.0 - 180.0
    return np.where(w == -180.0, 180.0, w)


def periodic_diff(a, b, period):
    d = (np.asarray(a) - np.asarray(b) + period / 2.0) % period - period / 2.0
    return np.abs(d)

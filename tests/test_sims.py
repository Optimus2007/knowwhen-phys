import numpy as np
import pytest

from src.sims import systems as S
from src.sims.core import integrate, crossings, wrap_deg, periodic_diff


def test_pendulum_energy_conserved():
    p = dict(g=9.81, L=1.3)
    tr = integrate(S.pendulum_rhs, [[np.radians(150), 0.4]], 40.0, p)
    ts = np.linspace(0, 40, 500)
    Y = tr.at(ts)[0]
    E = S.pendulum_energy(Y[0], Y[1], 2.0, 1.3, 9.81)
    assert np.max(np.abs(E - E[0])) / E[0] < 1e-7


@pytest.mark.parametrize("amp_deg", [2.0, 60.0, 150.0])
def test_pendulum_period_matches_elliptic(amp_deg):
    L, g = 0.8, 9.81
    T = S.pendulum_period(L, g, np.radians(amp_deg))
    tr = integrate(S.pendulum_rhs, [[np.radians(amp_deg), 0.0]], 2.5 * T, dict(g=g, L=L))
    # theta crosses zero going negative at T/4, 5T/4
    c = crossings(tr, lambda Y: Y[:, 0, :], direction=-1)[0]
    assert c[1] - c[0] == pytest.approx(T, rel=1e-7)
    if amp_deg < 5:
        assert T == pytest.approx(2 * np.pi * np.sqrt(L / g), rel=1e-3)


@pytest.mark.parametrize("zeta", [0.0, 0.1, 1.0, 2.5])
def test_spring_closed_form_matches_ode(zeta):
    m, k = 0.7, 40.0
    c = 2 * zeta * np.sqrt(k * m)
    tr = integrate(S.spring_rhs, [[0.1, -0.3]], 5.0, dict(m=m, k=k, c=c))
    ts = np.linspace(0, 5, 50)
    x, v = S.spring_xv(ts, m, k, c, 0.1, -0.3)
    Y = tr.at(ts)[0]
    assert np.allclose(Y[0], x, atol=1e-8)
    assert np.allclose(Y[1], v, atol=1e-7)


def test_spring_undamped_energy_conserved():
    m, k = 1.5, 20.0
    tr = integrate(S.spring_rhs, [[0.2, 0.5]], 30.0, dict(m=m, k=k, c=0.0))
    Y = tr.at(np.linspace(0, 30, 300))[0]
    E = 0.5 * k * Y[0] ** 2 + 0.5 * m * Y[1] ** 2
    assert np.ptp(E) / E[0] < 1e-8


def test_projectile_no_drag_range():
    v0, ang, g = 30.0, np.radians(35), 9.81
    Y0 = [[0, 0, v0 * np.cos(ang), v0 * np.sin(ang)]]
    tr = integrate(S.projectile_rhs, Y0, 2 * v0 * np.sin(ang) / g * 1.2, dict(g=g, kdrag=0.0))
    tl = crossings(tr, lambda Y: Y[:, 1, :], t0=0.1, direction=-1)[0][0]
    assert tr.at(tl)[0, 0] == pytest.approx(v0**2 * np.sin(2 * ang) / g, rel=1e-8)


def test_projectile_drag_loses_energy():
    Y0 = [[0, 0, 20.0, 20.0]]
    tr = integrate(S.projectile_rhs, Y0, 3.0, dict(g=9.81, kdrag=0.02))
    Y = tr.at(np.linspace(0, 3, 100))[0]
    E = 0.5 * (Y[2] ** 2 + Y[3] ** 2) + 9.81 * Y[1]
    assert np.all(np.diff(E) < 0)


def test_cartpole_matches_gymnasium():
    from gymnasium.envs.classic_control.cartpole import CartPoleEnv
    env = CartPoleEnv()
    env.reset(seed=0)
    env.tau = 1e-7
    for action, force in ((1, 10.0), (0, -10.0)):
        s = np.array([0.1, -0.2, 0.15, 0.3])
        env.state = s.copy()
        env.step(action)
        d_gym = (np.array(env.state) - s) / env.tau
        p = dict(mc=env.masscart, mp=env.masspole, l=env.length, g=env.gravity, F=force)
        d = S.cartpole_rhs(0.0, s[None, :], p)[0]
        assert d[1] == pytest.approx(d_gym[1], rel=1e-5)
        assert d[3] == pytest.approx(d_gym[3], rel=1e-5)


def test_cartpole_energy_conserved_without_force():
    p = dict(mc=1.0, mp=0.1, l=0.5, g=9.8)
    tr = integrate(S.cartpole_rhs, [[0, 0.3, np.radians(30), 0.5]], 10.0, p)
    Y = tr.at(np.linspace(0, 10, 300))[0]
    E = S.cartpole_energy(*Y, 1.0, 0.1, 0.5, 9.8)
    assert np.ptp(E) < 1e-8


def test_cartpole_lqr_stabilises():
    mc, mp, l, g = 1.0, 0.1, 0.5, 9.8
    kx, kv, kth, kw = S.cartpole_lqr(mc, mp, l, g)
    p = dict(mc=mc, mp=mp, l=l, g=g, kx=kx, kv=kv, kth=kth, kw=kw, Fmax=1e9)
    tr = integrate(S.cartpole_rhs, [[0.2, 0, np.radians(5), 0]], 15.0, p)
    assert np.all(np.abs(tr.final) < 1e-3)


def test_kepler_matches_numeric_orbit():
    r0, v0, gam = S.R_EARTH + 500.0, 8.2, np.radians(4.0)
    el = S.orbit_elements(r0, v0, gam)
    T = 2 * np.pi * np.sqrt(el["a"] ** 3 / S.MU_EARTH)
    Y0 = [[r0, 0, v0 * np.sin(gam), v0 * np.cos(gam)]]
    t = 3.37 * T
    tr = integrate(S.twobody_rhs, Y0, t, dict(mu=S.MU_EARTH), rtol=1e-12, atol=1e-9)
    xf = tr.final[0]
    r_num = np.hypot(xf[0], xf[1])
    r_an, v_an = S.kepler_radius(r0, v0, gam, t)
    assert r_num == pytest.approx(r_an, rel=1e-7)
    assert np.hypot(xf[2], xf[3]) == pytest.approx(v_an, rel=1e-7)
    E = 0.5 * (xf[2] ** 2 + xf[3] ** 2) - S.MU_EARTH / r_num
    assert E == pytest.approx(el["eps"], rel=1e-8)


def test_rocket_burnout_speed_bounds():
    m0, mf, isp = 500.0, 150.0, 250.0
    thrust = 3.0 * m0 * S.G0
    tb = (m0 - mf) * isp * S.G0 / thrust
    tr = integrate(S.rocket_rhs, [[0, 0, m0]], tb, dict(thrust=thrust, isp=isp, CdA=0.0))
    h, v, m = tr.final[0]
    assert m == pytest.approx(mf, rel=1e-9)
    dv = S.tsiolkovsky(isp, m0, mf)
    assert dv - S.G0 * tb <= v <= dv - S.gravity(h) * tb


def test_double_pendulum_energy_conserved():
    p = dict(m1=1.0, m2=0.7, L1=1.0, L2=0.8, g=9.81)
    tr = integrate(S.double_pendulum_rhs, [[2.0, -1.0, 0, 0]], 20.0, p)
    Y = tr.at(np.linspace(0, 20, 400))[0]
    E = S.double_pendulum_energy(*Y, 1.0, 0.7, 1.0, 0.8, 9.81)
    assert np.ptp(E) / abs(E[0]) < 1e-6


def test_acrobot_matches_gymnasium_and_conserves_energy():
    from gymnasium.envs.classic_control.acrobot import AcrobotEnv
    env = AcrobotEnv()
    s = np.array([0.4, -1.1, 0.3, 0.9])
    for a in (-1.0, 0.0, 1.0):
        d_gym = np.array(env._dsdt(np.append(s, a))[:4])
        d = S.acrobot_rhs(0.0, s[None, :], dict(torque=a))[0]
        assert np.allclose(d, d_gym, rtol=1e-12, atol=1e-12)
    tr = integrate(S.acrobot_rhs, [[2.5, 0.5, 0, 0]], 20.0, dict(torque=0.0))
    Y = tr.at(np.linspace(0, 20, 400))[0]
    E = S.acrobot_energy(*Y)
    assert np.ptp(E) < 1e-6


def test_cr3bp_jacobi_conserved():
    mu = S.MU_EM
    Y0 = [[0.3 - mu, 0, 0, 1.5]]
    tr = integrate(S.cr3bp_rhs, Y0, 10.0, dict(mu=mu))
    Y = tr.at(np.linspace(0, 10, 300))[0]
    C = S.jacobi_constant(*Y, mu)
    assert np.ptp(C) < 1e-7


def test_coupled_closed_form():
    m, k, kc = 0.5, 20.0, 2.0
    tr = integrate(S.coupled_rhs, [[0.1, 0.0, 0, 0]], 10.0, dict(m=m, k=k, kc=kc))
    ts = np.linspace(0, 10, 80)
    assert np.allclose(tr.at(ts)[0, 0], S.coupled_x1(ts, m, k, kc, 0.1, 0.0), atol=1e-9)


def test_batched_copies_are_independent_and_deterministic():
    p = dict(g=9.81, L=1.0)
    Y0 = np.array([[1.0, 0.0], [2.0, 0.5]])
    a = integrate(S.pendulum_rhs, Y0, 5.0, p).final
    b = integrate(S.pendulum_rhs, Y0, 5.0, p).final
    single = integrate(S.pendulum_rhs, Y0[1:], 5.0, p).final
    assert np.array_equal(a, b)
    assert np.allclose(a[1], single[0], atol=1e-8)


def test_wrap_and_periodic_diff():
    assert wrap_deg(190.0) == pytest.approx(-170.0)
    assert wrap_deg(-180.0) == pytest.approx(180.0)
    assert periodic_diff(179.0, -179.0, 360.0) == pytest.approx(2.0)

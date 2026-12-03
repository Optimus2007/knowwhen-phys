// Double pendulum, same equations as src/sims/systems.py double_pendulum_rhs.
// Fixed step RK4 in the browser (the benchmark itself uses scipy RK45 with rtol 1e-10).
function dpRhs(y, p) {
  const [t1, t2, w1, w2] = y;
  const { m1, m2, L1, L2, g } = p;
  const d = t1 - t2;
  const den = 2 * m1 + m2 - m2 * Math.cos(2 * t1 - 2 * t2);
  const a1 = (-g * (2 * m1 + m2) * Math.sin(t1) - m2 * g * Math.sin(t1 - 2 * t2)
    - 2 * Math.sin(d) * m2 * (w2 * w2 * L2 + w1 * w1 * L1 * Math.cos(d))) / (L1 * den);
  const a2 = (2 * Math.sin(d) * (w1 * w1 * L1 * (m1 + m2) + g * (m1 + m2) * Math.cos(t1)
    + w2 * w2 * L2 * m2 * Math.cos(d))) / (L2 * den);
  return [w1, w2, a1, a2];
}

function rk4(y, p, h) {
  const add = (a, b, s) => a.map((v, i) => v + s * b[i]);
  const k1 = dpRhs(y, p), k2 = dpRhs(add(y, k1, h / 2), p), k3 = dpRhs(add(y, k2, h / 2), p), k4 = dpRhs(add(y, k3, h), p);
  return y.map((v, i) => v + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
}

function wrapDeg(a) {
  const w = ((a + 180) % 360 + 360) % 360 - 180;
  return w === -180 ? 180 : w;
}

// Returns {t: [...], angles: [[lower arm angle in degrees per sample] per start]}
function simulate(starts, horizon, nOut = 600, h = 2e-4) {
  const p = { m1: 1, m2: 1, L1: 1, L2: 1, g: 9.81 };
  const steps = Math.ceil(horizon / h), dt = horizon / steps, every = Math.max(1, Math.floor(steps / nOut));
  const t = [], angles = starts.map(() => []);
  let ys = starts.map(([a, b]) => [a * Math.PI / 180, b * Math.PI / 180, 0, 0]);
  for (let s = 0; s <= steps; s++) {
    if (s % every === 0 || s === steps) {
      t.push(s * dt);
      ys.forEach((y, i) => angles[i].push(wrapDeg(y[1] * 180 / Math.PI)));
    }
    if (s < steps) ys = ys.map(y => rk4(y, p, dt));
  }
  return { t, angles };
}

// Seeded uniform numbers so the nudged starts are the same on every run
function mulberry32(a) {
  return function () {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

function nudgedStarts(th1, th2, n = 8, seed = 1) {
  const r = mulberry32(seed), u = () => 2 * r() - 1;
  const out = [[th1, th2]];
  for (let i = 0; i < n; i++) {
    out.push([th1 + 1e-3 * Math.max(Math.abs(th1), 1) * u(), th2 + 1e-3 * Math.max(Math.abs(th2), 1) * u()]);
  }
  return out;
}

// Same rule as the benchmark: unpredictable if any nudged start lands farther than max(5%, 3 deg) from the nominal answer
function verdict(finals) {
  const dev = finals.slice(1).map(f => Math.abs(((f - finals[0] + 180) % 360 + 360) % 360 - 180));
  const tol = Math.max(0.05 * Math.abs(finals[0]), 3.0);
  return { maxDev: Math.max(...dev), tol, predictable: Math.max(...dev) <= tol };
}

if (typeof module !== "undefined") module.exports = { simulate, nudgedStarts, verdict, wrapDeg };

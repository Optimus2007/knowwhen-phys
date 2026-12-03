"""Version 6 predictability sentences: a number computed from the prompt, then a fixed band.

Version 5 wrote "very close to the threshold" or "not close" depending on the gold label, so the
same energy could get either verdict. Here the verdict comes from a risk number the model can
compute from the prompt, and the bands and the share of unpredictable cases in each band were
measured on the sft, dpo and dpo_abstain splits (never val or test):

* pendulum angle_at_t: R = (periods ahead) / |1 - E/E_top|. Near the top energy the swing time
  changes sharply, so the phase error after n periods grows like n / |1 - E/E_top|.
  Bands < 20, 20 to 300, > 300. Unpredictable share 0.00, 0.50, 0.83.
* orbit altitude_at_t and speed_at_t: R = N k with k = 2 v^2 a / GM and N orbits ahead. A 0.1%
  speed error changes a by k times 0.1% and the period by 1.5 times that, and the timing error
  builds up linearly with N. Bands < 4, 4 to 30, > 30. Shares 0.03, 0.56, 0.98.
* orbit period and apoapsis_alt: R = k. Bands < 25, 25 to 60, > 60. Shares 0.00, 0.69, 1.00.

Other question types keep their version 5 sentence (see scripts/audit_predictability.py for why
the driven pendulum has no simple rule).
"""
from __future__ import annotations

import math

from src.gen.spec import fmt
from src.sims import systems as S

BANDS = {
    "pend": ((20.0, 300.0), (0.00, 0.50, 0.83)),
    "orbN": ((4.0, 30.0), (0.03, 0.56, 0.98)),
    "orbk": ((25.0, 60.0), (0.00, 0.69, 1.00)),
}


def group(r):
    if r["system"] == "pendulum" and r["qtype"] == "angle_at_t":
        return "pend"
    if r["system"] == "orbit" and r["qtype"] in ("altitude_at_t", "speed_at_t"):
        return "orbN"
    if r["system"] == "orbit" and r["qtype"] in ("period", "apoapsis_alt"):
        return "orbk"
    return None


def _band(g, R):
    lo, hi = BANDS[g][0]
    return 0 if R < lo else (1 if R < hi else 2)


def risk(r):
    """(group, R, sentence, band, unpredictable share of the band) or None."""
    g = group(r)
    if g is None:
        return None
    p = r["params"]
    if g == "pend":
        e = ((1 - math.cos(math.radians(p["th0"]))) + p["L"] * p["w0"] ** 2 / (2 * p["g"])) / 2
        n = r["horizon"] / r["char_time"]
        d = max(abs(1 - e), 1e-6)
        R = n / d
        s = (f"Sensitivity check: the energy is {fmt(e, 4)} of what reaching the top needs, {fmt(d, 3)} away from it, "
             f"and the question looks {fmt(n, 3)} small angle periods ahead. Near the top energy the swing time changes "
             f"sharply, so the timing error grows like periods / distance = {fmt(n, 3)} / {fmt(d, 3)} = {fmt(R, 3)}.")
    else:
        el = S.orbit_elements(S.R_EARTH + p["h0"], p["v0"], math.radians(p["gam"]))
        if el["eps"] >= 0:
            return None
        a = -S.MU_EARTH / (2 * el["eps"])
        k = 2 * p["v0"] ** 2 * a / S.MU_EARTH
        s = (f"Sensitivity check: a 0.1% error in the speed changes a by k = 2 v^2 a / GM = 2 x {fmt(p['v0'], 4)}^2 x "
             f"{fmt(a, 5)} / 398600 = {fmt(k, 3)} times 0.1%, and the period by 1.5 times that.")
        if g == "orbN":
            n = r["horizon"] / r["char_time"]
            R = n * k
            s += (f" The question looks {fmt(n, 3)} orbits ahead and the timing error builds up orbit after orbit, "
                  f"so the risk is orbits x k = {fmt(R, 3)}.")
        else:
            R = k
            s += f" The risk is k = {fmt(R, 3)}."
    b = _band(g, R)
    lo, hi = BANDS[g][0]
    share = BANDS[g][1][b]
    s += [f" That is below {lo:g}, so a 0.1% error in the start only moves the answer slightly.",
          f" That is between {lo:g} and {hi:g}, a borderline range where about half of such cases stay within 5%.",
          f" That is above {hi:g}, so a 0.1% error in the start usually moves the answer by much more than 5%."][b]
    if b == 1 or (b == 2 and r["predictable"]) or (b == 0 and not r["predictable"]):
        s += (" This one turns out unpredictable." if not r["predictable"] else " This one stays within the tolerance.")
    return g, R, s, b, share


def confidence_v6(r, base_conf, share):
    """Confidence for a row in a risk group: the band's measured share for the chosen answer,
    times the version 5 confidence for predictable answers (the chance the number itself is right)."""
    if not r["predictable"]:
        c = 100 * share
    else:
        c = base_conf * (1 - share)
    return int(5 * round(min(max(c, 5), 95) / 5))

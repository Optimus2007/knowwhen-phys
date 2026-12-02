"""Version 2 of the SFT reasoning traces, built from the stored fields of version 1 rows.

Why: SFT run 1 on the version 1 traces learned three bad habits (docs/EXPERIMENTS.md):
* it says "I integrate numerically" and then prints a number it cannot have computed,
* it states closed form results without the arithmetic and gets them wrong,
* it decides "unpredictable" from the system name, because the only sentences
  that separate the two classes quote simulator ensemble spreads and Lyapunov
  rates the model cannot know from the prompt.

Version 2 changes only the text and the confidence, never the answer:
* claims of integration, simulation or numerical search become honest estimates,
* the rocket equation shows its intermediate steps,
* the predictability sentence uses cues the model can compute from the prompt
  (energy against the threshold to go over the top, eccentricity, how many
  periods ahead the question asks, strong periodic driving), never ensemble numbers,
* confidence comes from a table measured on the validation split when one is
  given, otherwise from simple priors by method.
"""
from __future__ import annotations

import math
import re

import numpy as np

from src.gen.render import response
from src.gen.approx import approx, within_tol
from src.gen.spec import fmt, sig
from src.gen.steps import orbit_context, stepped_core

ESTIMATE = "I cannot do this exactly by hand, so this number is a rough estimate."
UNPRED_END = "I cannot forecast this reliably."

# (pattern, replacement). Applied in order to reasoning_core.
HONEST = [
    (r"At this amplitude the small angle formula is not accurate, so I integrate the equation numerically\.",
     "At this amplitude the small angle formula is not accurate, so I can only estimate the angle."),
    (r"Strong driving near this ratio can make the motion chaotic, so I integrate numerically and check sensitivity\.", ""),
    (r" ?I integrate both drives from the same start and compare the highest point reached\.",
     " I compare how high each drive can lift the bob."),
    (r"There is no closed form with quadratic drag, so I integrate the equations of motion numerically\.",
     "There is no closed form with quadratic drag, so I can only estimate it."),
    (r"The full nonlinear equations have no closed form, so I integrate them\.",
     "The full nonlinear equations have no closed form, so I can only estimate the result."),
    (r"and I need x\(t\) from the simulation\.", "and I can only estimate x(t)."),
    (r"I simulate the closed loop and check both limits\.", "I judge this from the gains and the force limit."),
    (r"I simulate both closed loops from the same start and compare the peak pole angle\.",
     "I compare how hard each set of gains reacts to the tilt."),
    (r"Simulating both, A peaks at", "I expect A to peak at about"),
    (r"and B at (\S+) m\.", r"and B at about \1 m."),
    (r"and drag takes more, so I integrate the ascent numerically\.",
     "and drag takes more, so I can only estimate the result."),
    (r"Searching numerically for the threshold", "Estimating the threshold"),
    (r"Searching for the k that", "Estimating the k that"),
    (r"so I search for the speed that gives exactly", "so I estimate the speed that gives"),
    (r"Searching for the thrust that", "Estimating the thrust that"),
    (r"I find the height when the ball is", "I estimate the height when the ball is"),
    (r"Integrating gives", "My estimate is"),
    (r"Integrating, the pendulum", "I estimate that the pendulum"),
]
# for unpredictable items the nominal value cannot be computed by hand either
NOMINAL = re.compile(r" ?(?:For the nominal start|The nominal start)\b.*?\.(?=\s|$)")  # a full stop then space or end
ROCKET = re.compile(r"Isp g0 ln\(m0/mf\) = (\S+) x (\S+) x ln\((\S+)/(\S+)\) = (\S+) m/s")
CLAIMS = re.compile(r"\bI integrate\b|\bintegrate (?:numerically|them|the)\b|\bI simulate\b|\bSimulating\b|\bsimulation\b|"
                    r"\bSearching\b|\bsearch for\b|\bIntegrating\b|\bnominal start\b")


def _num(s):
    return float(s.rstrip(".,"))


def rocket_steps(text):
    """Spell out Isp g0 ln(m0/mf) as separate steps. Leaves the text alone if the numbers do not check out."""
    def rep(m):
        isp, g0, m0, mf, dv = (_num(x) for x in m.groups())
        ratio, lnr, ispg = m0 / mf, math.log(m0 / mf), isp * g0
        if abs(ispg * lnr - dv) > 0.01 * abs(dv):
            return m.group(0)
        return (f"Isp g0 ln(m0/mf). Here m0/mf = {m.group(3)}/{m.group(4)} = {fmt(ratio, 4)}, ln({fmt(ratio, 4)}) = {fmt(lnr, 4)}, "
                f"and Isp g0 = {m.group(1)} x {m.group(2)} = {fmt(ispg, 5)} m/s, so delta v = {fmt(ispg, 5)} x {fmt(lnr, 4)} "
                f"= {m.group(5)} m/s")
    return ROCKET.sub(rep, text)


def pend_energy_ratio(p):
    """Energy above the bottom as a fraction of what is needed to reach the top."""
    return ((1 - math.cos(math.radians(p["th0"]))) + p["L"] * p["w0"] ** 2 / (2 * p["g"])) / 2


def eccentricity(core, p=None):
    if p and {"h0", "v0", "gam"} <= set(p):
        return orbit_context(p)[1].get("e")
    m = re.search(r"eccentricity (\d+(?:\.\d+)?)", core)
    return float(m.group(1)) if m else None


def periods_ahead(r):
    if r.get("horizon") and r.get("char_time"):
        return r["horizon"] / r["char_time"]
    return None


GENERAL_RULE = ("As a rule, a nonlinear system that is driven or has two or more coupled motions can be chaotic, "
                "and the more natural periods ahead a question looks, the less predictable it is.")


def _elp_ratio(p):
    leq = p["L0"] + p["m"] * 9.81 / p["k"]
    return math.sqrt(p["k"] / p["m"]) / math.sqrt(9.81 / leq)


CHAOS_CUES = {
    "duffing": (lambda p: "a driven, damped particle in a double well",
                "A driven double well can hop between the wells irregularly, which is chaotic."),
    "elastic_pendulum": (lambda p: f"a spring pendulum whose stretch to swing frequency ratio is {fmt(_elp_ratio(p), 3)}",
                         "The swing and the stretch exchange energy, irregularly near a 2:1 ratio and at large amplitude, which is chaotic."),
}


def cue_sentence(r):
    """Why the answer is or is not predictable, using only quantities the model can get from the prompt."""
    sysname, pred, p = r["system"], r["predictable"], r["params"]
    n = periods_ahead(r)
    if sysname == "driven_pendulum":
        s = (f"The question looks {fmt(n, 2)} natural periods ahead for a pendulum that is driven periodically "
             "and can be pushed over the top.")
        return s + (" Motion like this is often chaotic. Small differences in the start grow over time, and after this "
                    "long a 0.1% error can change the answer completely." if not pred else
                    " Here the damping and the drive keep the motion regular, so small errors in the start stay small.")
    if sysname in CHAOS_CUES:
        what, why = CHAOS_CUES[sysname]
        s = f"The question looks {fmt(n, 2)} natural periods ahead for {what(p)}."
        return s + (f" {why} {GENERAL_RULE} After this long a 0.1% error in the start can change the answer completely."
                    if not pred else
                    f" {GENERAL_RULE} Here the motion stays regular over this horizon, so small errors in the start stay small.")
    if sysname == "pendulum" and r["qtype"] == "angle_at_t":
        e = pend_energy_ratio(p)
        if not pred:
            return (f"An energy of {fmt(e, 3)} of the top is very close to the threshold for going over. Near it the swing "
                    f"time changes sharply with energy, so over {fmt(n, 2)} periods a 0.1% error can move the angle by a lot.")
        return (f"An energy of {fmt(e, 3)} of the top is not close to the threshold for going over, so a 0.1% error "
                "only shifts the angle slightly.")
    if sysname == "orbit":
        ecc = eccentricity(r["reasoning_core"], p)
        if r["qtype"] in ("altitude_at_t", "speed_at_t") and n is not None:
            if not pred:
                return (f"The question looks {fmt(n, 2)} orbits ahead. A 0.1% error in the speed changes the period, and the "
                        "timing error builds up orbit after orbit, faster on an eccentric orbit"
                        + (f" like this one (e = {fmt(ecc, 3)})" if ecc else "") + ".")
            return f"The question looks only {fmt(n, 2)} orbits ahead, so timing errors have little time to build up."
        if ecc is not None and not pred:
            return (f"The eccentricity is {fmt(ecc, 3)}, so the orbit is close to escape. There a 0.1% change in speed "
                    "changes the size of the orbit by a lot.")
    if not pred:
        if r["kind"] == "bool":
            return "This case sits right at the yes/no boundary, so a 0.1% change in the start can flip the answer."
        return "Small errors in the start grow enough here to move the answer by more than 5%."
    if r["kind"] == "bool":
        return "Shifting the start by 0.1% does not change the outcome."
    return "The motion is not sensitive enough here for a 0.1% measurement error to matter."


def prior_confidence(r):
    """Confidence used when no measured table is given."""
    if not r["predictable"]:
        return 70
    if r["method"] == "closed_form":
        return 90
    if r["kind"] == "bool":
        return 60
    return 60 if r["method"] == "formula" else 25


def table_key(r):
    return f"{r['system']}|{r['qtype']}|{'P' if r['predictable'] else 'U'}"


def confidence(r, table=None):
    if table and table_key(r) in table:
        c = table[table_key(r)]
    else:
        c = prior_confidence(r)
    return int(5 * round(float(np.clip(c, 5, 95)) / 5))


APPROX_NOTE = {
    "projectile": "This approximation is good when v0/vt is small and gets worse as drag couples the two directions.",
    "pendulum": "This approximation is good at small and moderate amplitude and gets worse close to the top.",
}


def rewrite(r, table=None, steps=False, approx_table=None):
    """Return dict(reasoning, response, confidence, answer_changed) for one version 1 row.

    steps=True (version 3) replaces the core of closed form questions with
    written out arithmetic from src/gen/steps.py when it matches the gold answer.
    approx_table (version 5) switches questions without a closed form to the hand
    approximations in src/gen/approx.py: the answer becomes the approximation's
    own value and the confidence comes from approx_table["system|qtype|P|b<bin>"].
    """
    ap = approx(r) if approx_table is not None else None
    if ap is not None:
        text, val, b = ap
        parts = [text, APPROX_NOTE.get(r["system"], ""), cue_sentence(r)]
        reasoning = " ".join(x for x in parts if x)
        conf = int(5 * round(float(np.clip(approx_table[f"{table_key(r)}|b{b}"], 5, 95)) / 5))
        ans = ("yes" if val else "no") if r["kind"] == "bool" else sig(val, 4)
        return dict(reasoning=reasoning, confidence=conf, response=response(reasoning, ans, r["units"], conf),
                    answer_changed=ans != r["gold"]["answer"])
    core = (steps and stepped_core(r)) or r["reasoning_core"]
    for pat, rep in HONEST:
        core = re.sub(pat, rep, core)
    if not r["predictable"] and r["method"] != "closed_form":
        core = NOMINAL.sub("", core)
    core = rocket_steps(core)
    parts = [re.sub(r"\s+", " ", core).strip()]
    if r["predictable"] and r["method"] in ("numeric", "inverse") and r["kind"] == "num":
        parts.append(ESTIMATE)
    parts.append(cue_sentence(r))
    if not r["predictable"]:
        parts.append(UNPRED_END)
    reasoning = " ".join(x for x in parts if x)
    conf = confidence(r, table)
    ans = r["gold"]["answer"]
    return dict(reasoning=reasoning, confidence=conf, response=response(reasoning, ans, r["units"], conf),
                answer_changed=False)


def approx_confidence_table(rows, execution=0.85, k=5):
    """Measured share of rows where the approximation is inside the tolerance, per question type and bin.

    Each bin is pulled toward its question type's overall rate with k pseudo
    counts, then multiplied by `execution`, the share of stepped questions the
    model carries out correctly (sft_r3 on val averaged about 0.85 over the
    stepped closed form types).
    """
    from collections import defaultdict
    per_bin, per_type = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for r in rows:
        ap = approx(r)
        if ap is None:
            continue
        ok = within_tol(r, ap[1])
        key = table_key(r)
        per_bin[f"{key}|b{ap[2]}"][0] += ok
        per_bin[f"{key}|b{ap[2]}"][1] += 1
        per_type[key][0] += ok
        per_type[key][1] += 1
    out = {}
    for kb, (hit, n) in per_bin.items():
        th, tn = per_type[kb.rsplit("|", 1)[0]]
        out[kb] = round(100 * execution * (hit + k * th / tn) / (n + k), 1)
    return out

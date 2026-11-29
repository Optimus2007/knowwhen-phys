"""Test set freezing and leakage detection.

Three checks, any one of which counts as a leak:
1. exact or normalised prompt match with a test item,
2. same system, the same set of parameters, and every parameter within 2%
   (a near duplicate scenario),
3. the training prompt contains every scenario number of a test prompt (at
   least 3 numbers after removing common constants such as g). This catches
   rephrased copies, for example data returned by Adaption.
Training data must also never contain a held out system.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from src.gen.render import CONVENTIONS, FORMAT_HINT
from src.gen.spec import GENERATOR_VERSION, HELDOUT_SYSTEMS, RANGES

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "bench"
TEST_SPLITS = ["test_id", "test_ood_params", "test_ood_systems"]
NEAR_TOL = 0.02
MIN_SHARED_NUMBERS = 3
# Constants that appear in many prompts. They are not evidence of a shared scenario.
CONSTANTS = {0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 12.0, 100.0, 180.0, 2.4, 9.8, 9.81, 9.80665, 0.47, 1.225, 8.5, 8500.0,
             6378.0, 6371.0, 398600.0, 384400.0, 0.01215, 1.5}

HELDOUT_KEYWORDS = ["double pendulum", "acrobot", "three body", "three-body", "two stage", "stage 2", "coupling spring",
                    "jacobi"]


def canonical(item):
    keep = {k: item[k] for k in ("id", "split", "system", "qtype", "params", "prompt", "gold")}
    return json.dumps(keep, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_test_items():
    items = []
    for s in TEST_SPLITS:
        with open(BENCH / f"{s}.jsonl") as f:
            items += [json.loads(l) for l in f if l.strip()]
    return items


def write_manifest():
    splits = {}
    for s in TEST_SPLITS:
        with open(BENCH / f"{s}.jsonl") as f:
            items = [json.loads(l) for l in f if l.strip()]
        hashes = {it["id"]: sha(canonical(it)) for it in items}
        splits[s] = dict(n=len(items), digest=sha("".join(hashes[k] for k in sorted(hashes))), items=hashes)
    m = dict(generator_version=GENERATOR_VERSION, hash="sha256 of canonical JSON of id, split, system, qtype, params, prompt, gold",
             digest=sha("".join(splits[s]["digest"] for s in TEST_SPLITS)), splits=splits)
    with open(BENCH / "manifest.json", "w") as f:
        json.dump(m, f, indent=1, sort_keys=True)
    return m


def verify_manifest():
    """Return a list of problems; empty means the test files match the frozen manifest."""
    with open(BENCH / "manifest.json") as f:
        m = json.load(f)
    problems = []
    for s in TEST_SPLITS:
        with open(BENCH / f"{s}.jsonl") as f:
            items = [json.loads(l) for l in f if l.strip()]
        want = m["splits"][s]["items"]
        got = {it["id"]: sha(canonical(it)) for it in items}
        if set(got) != set(want):
            problems.append(f"{s}: item ids differ from manifest")
        bad = [k for k in got if k in want and got[k] != want[k]]
        if bad:
            problems.append(f"{s}: {len(bad)} items changed since freezing, e.g. {bad[0]}")
    return problems


def strip_boilerplate(prompt):
    p = prompt.replace(FORMAT_HINT, " ")
    for c in CONVENTIONS:
        p = p.replace(c, " ")
    return p


def norm_prompt(prompt):
    return re.sub(r"\s+", " ", strip_boilerplate(prompt).lower()).strip()


NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.I)


def numbers(prompt):
    out = set()
    for tok in NUM_RE.findall(strip_boilerplate(prompt)):
        try:
            v = float(tok)
        except ValueError:
            continue
        if abs(v) not in CONSTANTS:
            out.add(abs(v))
    return out


def _flat_params(params):
    flat = {}
    for k, v in params.items():
        if isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                flat[f"{k}[{i}]"] = float(x)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            flat[k] = float(v)
    return flat


def _close(a, b, key, system):
    rng = RANGES.get(system, {}).get(key.split("[")[0])
    floor = 0.0
    if rng is not None and not rng[4]:
        floor = NEAR_TOL * (rng[1] - rng[0])
    return abs(a - b) <= max(NEAR_TOL * max(abs(a), abs(b)), floor, 1e-12)


class NearDuplicateIndex:
    def __init__(self, tests):
        self.prompts = {}
        self.norm = {}
        self.by_system = defaultdict(list)
        self.by_number = defaultdict(set)
        self.test_numbers = {}
        for t in tests:
            self.prompts[sha(t["prompt"])] = t["id"]
            self.norm[sha(norm_prompt(t["prompt"]))] = t["id"]
            self.by_system[t["system"]].append((t["id"], _flat_params(t["params"])))
            nums = numbers(t["prompt"])
            if len(nums) >= MIN_SHARED_NUMBERS:
                self.test_numbers[t["id"]] = nums
                for v in nums:
                    self.by_number[v].add(t["id"])

    def find(self, row):
        """Return (reason, test_id) for the first leak found, or None."""
        prompt = row.get("prompt") or ""
        h = sha(prompt)
        if h in self.prompts:
            return ("exact_prompt", self.prompts[h])
        hn = sha(norm_prompt(prompt))
        if hn in self.norm:
            return ("normalised_prompt", self.norm[hn])
        system = row.get("system")
        if system and row.get("params"):
            fp = _flat_params(row["params"])
            for tid, tp in self.by_system.get(system, []):
                if set(fp) == set(tp) and all(_close(fp[k], tp[k], k, system) for k in fp):
                    return ("near_duplicate_params", tid)
        nums = numbers(prompt)
        if len(nums) >= MIN_SHARED_NUMBERS:
            cand = None
            for v in nums:
                ids = self.by_number.get(v)
                if ids:
                    cand = set(ids) if cand is None else cand | ids
            for tid in cand or ():
                if self.test_numbers[tid] <= nums:
                    return ("all_test_numbers_present", tid)
        return None

    def is_leak(self, row):
        return self.find(row) is not None


def near_duplicate_index(tests):
    return NearDuplicateIndex(tests)


def heldout_violation(row):
    if row.get("system") in HELDOUT_SYSTEMS:
        return f"held out system {row['system']}"
    text = (row.get("prompt") or "").lower()
    for kw in HELDOUT_KEYWORDS:
        if kw in text:
            return f"held out keyword '{kw}'"
    return None

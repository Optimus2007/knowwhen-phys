"""Run a short Python program written by the model, with limits.

The program runs in a fresh `python -I` subprocess with a time limit, a CPU limit, an empty
environment and only numpy, scipy and math importable. The helper functions in
`src/tool/helpers.py` (nudge, check, wrap180) are put in front of the program, so a program
only has to define the physics and call check(...).

This is a guard against mistakes, not a security boundary for hostile code.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

HELPERS = (Path(__file__).with_name("helpers.py")).read_text()
ALLOWED_IMPORTS = {"math", "numpy", "scipy", "json", "cmath"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars"}


@dataclass
class Run:
    ok: bool
    stdout: str
    error: str


def static_check(code: str) -> str | None:
    """Return an error message if the program uses something outside the allowed set."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno})"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"ImportError: only {sorted(ALLOWED_IMPORTS)} can be imported, not {a.name}"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return f"ImportError: only {sorted(ALLOWED_IMPORTS)} can be imported, not {node.module}"
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"NameError: {node.id} is not allowed"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"AttributeError: {node.attr} is not allowed"
    return None


def _limits(cpu_s):
    def apply():
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        try:
            resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
        except (ValueError, OSError):
            pass  # macOS does not support RLIMIT_AS
    return apply


def run(code: str, timeout: float = 30.0, max_out: int = 2000) -> Run:
    err = static_check(code)
    if err:
        return Run(False, "", err)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "prog.py"
        path.write_text(HELPERS + "\n\n# ---- program ----\n" + code)
        try:
            p = subprocess.run([sys.executable, "-I", str(path)], cwd=d, capture_output=True, text=True,
                               timeout=timeout, env={"PATH": os.defpath, "OMP_NUM_THREADS": "1"},
                               preexec_fn=_limits(int(timeout) + 1))
        except subprocess.TimeoutExpired:
            return Run(False, "", f"TimeoutError: the program ran longer than {timeout:.0f} s")
    out = p.stdout[-max_out:]
    if p.returncode != 0:
        tb = p.stderr.strip().splitlines()
        return Run(False, out, "\n".join(tb[-3:])[-max_out:] if tb else f"exit code {p.returncode}")
    return Run(True, out, "")

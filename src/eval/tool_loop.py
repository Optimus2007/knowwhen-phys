"""Tool mode generation loop, independent of the model backend.

gen(pairs, max_new, stop) takes a list of (prompt, assistant_text_so_far) and returns the new
text for each. The loop lets the model write until the ```output fence, runs the last
```python block in the sandbox, appends the printed output, and lets the model finish.

The score uses only the text after the output block (`final`), so the RESULT line printed by the
program is never mistaken for the model's own answer. `transcript` keeps everything.
"""
from __future__ import annotations

import re

from src.tool.format import OUTPUT_OPEN, STOP
from src.tool.sandbox import run

CODE = re.compile(r"```python\n(.*?)```", re.S)


def last_code(text):
    blocks = CODE.findall(text)
    return blocks[-1] if blocks else None


def tool_generate(gen, prompts, max_new=1024, max_new_after=320, timeout=60):
    first = gen([(p, "") for p in prompts], max_new, STOP)
    out = [None] * len(prompts)
    second_idx, second_pairs = [], []
    for i, (p, t) in enumerate(zip(prompts, first)):
        if STOP not in t:
            out[i] = dict(transcript=t, final=t, ran=False, run_ok=None)
            continue
        head = t[: t.index(STOP)]
        code = last_code(head)
        if code is None:
            r_text, ok = "ERROR: no ```python block before the output fence", False
        else:
            r = run(code, timeout=timeout)
            r_text, ok = ((r.stdout.strip() or "(no output)") if r.ok else f"ERROR: {r.error}"), r.ok
        so_far = head + OUTPUT_OPEN + r_text + "\n```\n"
        out[i] = dict(transcript=so_far, final="", ran=True, run_ok=ok)
        second_idx.append(i)
        second_pairs.append((p, so_far))
    if second_pairs:
        for i, t in zip(second_idx, gen(second_pairs, max_new_after, None)):
            out[i]["transcript"] += t
            out[i]["final"] = t
    return out

"""Launch an AutoScientist run from a named config, or check on one.

    python scripts/adaption_train.py launch sft_r1
    python scripts/adaption_train.py status sft_r1

Every launch is logged to outputs/adaption/train_<name>.json and must be
logged by hand in docs/EXPERIMENTS.md. Only launch configs the owner approved.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from adaption_estimate import dump  # noqa: E402  (also loads .env)
from adaption import Adaption  # noqa: E402

CONFIGS = {
    # approved 2026-11-30: 1 iteration to measure the real cost, LR 1e-4 instead of the suggested 1e-5
    "sft_r1": dict(
        dataset_id="91e92855-8acc-4a0a-8641-2787870f253b",
        model="Qwen/Qwen3.5-4B",
        training_method="instruction",
        data_format="chat",
        max_iterations=1,
        hyperparams=dict(learning_rate=1e-4),
        idempotency_key="knowwhen-phys-sft-r1",
    ),
    # approved 2026-12-01 (balance 600): same settings as sft_r1, only the data changes (version 2 traces)
    "sft_r2": dict(
        dataset_id="c490acfb-755d-4a4e-b6de-040c6fbf6b54",
        model="Qwen/Qwen3.5-4B",
        training_method="instruction",
        data_format="chat",
        max_iterations=1,
        hyperparams=dict(learning_rate=1e-4),
        idempotency_key="knowwhen-phys-sft-r2",
    ),
    # same settings, version 3 traces with written out arithmetic (dataset uploaded 2026-12-02)
    "sft_r3": dict(
        dataset_id="0956fbd0-72db-459b-b2d8-8c8a26f65f5b",
        model="Qwen/Qwen3.5-4B",
        training_method="instruction",
        data_format="chat",
        max_iterations=1,
        hyperparams=dict(learning_rate=1e-4),
        idempotency_key="knowwhen-phys-sft-r3",
    ),
    # same settings, version 4 traces (smaller eccentricity step, confidence from sft_r3 on val)
    "sft_r4": dict(
        dataset_id="d98a8cda-b521-4dfb-affb-f3a97d814569",
        model="Qwen/Qwen3.5-4B",
        training_method="instruction",
        data_format="chat",
        max_iterations=1,
        hyperparams=dict(learning_rate=1e-4),
        idempotency_key="knowwhen-phys-sft-r4",
    ),
    # alignment (SFT on chosen, then DPO) on 18,992 preference pairs: abstain, commit and confidence pairs
    "align_r1": dict(
        dataset_id="f4003ba3-fb79-40c8-ab74-8b1eef6a4a78",
        model="Qwen/Qwen3.5-4B",
        training_method="alignment",
        data_format="chat",
        max_iterations=1,
        hyperparams=dict(learning_rate=1e-4),
        idempotency_key="knowwhen-phys-align-r1",
    ),
    # same settings as sft_r4, version 5 traces: hand approximations, Duffing and elastic pendulum rows,
    # confidence from sft_r4 on val
    "sft_r5": dict(
        dataset_id="4404eba9-fd62-4f5b-bb36-df10df12f00c",
        model="Qwen/Qwen3.5-4B",
        training_method="instruction",
        data_format="chat",
        max_iterations=1,
        hyperparams=dict(learning_rate=1e-4),
        idempotency_key="knowwhen-phys-sft-r5",
    ),
    # same settings as sft_r5, version 6: computed risk sentences for pendulum and orbit rows, plus 6,119 tool mode rows
    "sft_r6": dict(
        dataset_id="186d0e8d-8f65-4c04-be4c-a5d7b1e92706",
        model="Qwen/Qwen3.5-4B",
        training_method="instruction",
        data_format="chat",
        max_iterations=1,
        hyperparams=dict(learning_rate=1e-4),
        idempotency_key="knowwhen-phys-sft-r6",
    ),
    # same settings as sft_r6, version 7: v6 plus 289 tool rows (x3) on duffing and elastic pendulum with
    # run 6's own code and the confidence set to its measured hit rate there (15 for answers, 35 for "unpredictable")
    "sft_r7": dict(
        dataset_id="ca7a381a-f975-4ca4-a055-7328dccab76e",
        model="Qwen/Qwen3.5-4B",
        training_method="instruction",
        data_format="chat",
        max_iterations=1,
        hyperparams=dict(learning_rate=1e-4),
        idempotency_key="knowwhen-phys-sft-r7",
    ),
    # DPO warm started from the sft_r5 adapter (private HF repo). Alignment run 1 lost the format at
    # learning rate 1e-4, so: learning rate 5e-6 and rpo_alpha 1.0 (an SFT loss on the chosen answers).
    # Pairs v3: confidence from sft_r5 on val, approximation confidences rescaled to measured accuracy.
    "align_r2": dict(
        dataset_id="8f12bded-5190-43cc-a2f6-a9a7049001c2",  # pairs v3
        model="Qwen/Qwen3.5-4B",
        warm_start=dict(hf_repo="kungfupanda12/knowwhen-phys-sft-r5"),
        training_method="alignment",
        data_format="chat",
        max_iterations=1,
        hyperparams=dict(learning_rate=5e-6, dpo_beta=0.1, rpo_alpha=1.0),
        idempotency_key="knowwhen-phys-align-r2",
    ),
    # align_r2 failed as unstable after 85 minutes with no iteration finished. Change one thing: drop rpo_alpha
    # (the only setting not used by alignment run 1, which trained to the end), keep the low learning rate.
    "align_r3": dict(
        dataset_id="8f12bded-5190-43cc-a2f6-a9a7049001c2",  # pairs v3
        model="Qwen/Qwen3.5-4B",
        warm_start=dict(hf_repo="kungfupanda12/knowwhen-phys-sft-r5"),
        training_method="alignment",
        data_format="chat",
        max_iterations=1,
        hyperparams=dict(learning_rate=5e-6, dpo_beta=0.1),
        idempotency_key="knowwhen-phys-align-r3",
    ),
}


def main():
    action, name = sys.argv[1], sys.argv[2]
    c = Adaption(max_retries=5)
    log = ROOT / "outputs/adaption" / f"train_{name}.json"
    if action == "launch":
        if log.exists() and json.loads(log.read_text()).get("run"):
            sys.exit(f"{name} was already launched, see {log}")
        run = dump(c.autoscientist.create(**CONFIGS[name]))
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(dict(config=CONFIGS[name], run=run), indent=1, default=str))
        print(json.dumps(run, indent=1, default=str))
    elif action == "status":
        state = json.loads(log.read_text())
        rid = state["run"].get("experiment_id") or state["run"].get("id")
        print(json.dumps(dump(c.autoscientist.get(rid)), indent=1, default=str))


if __name__ == "__main__":
    main()

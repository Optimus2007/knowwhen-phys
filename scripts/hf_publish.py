"""Publish the release model and the benchmark as PUBLIC Hugging Face repos.

    python scripts/hf_publish.py model   # outputs/adapters/sft_r6 -> <user>/knowwhen-phys (run 5 stays under tag sft-r5)
    python scripts/hf_publish.py bench   # outputs/release/knowwhen-phys-bench -> datasets/<user>/knowwhen-phys-bench
    python scripts/hf_publish.py space   # space/ -> spaces/<user>/knowwhen-phys-demo

Only the files listed here are sent. Reads HF_TOKEN from .env and never prints it.
Run scripts/stage_bench_release.py before publishing the benchmark.
"""
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "outputs/adapters/sft_r6"
BENCH = ROOT / "outputs/release/knowwhen-phys-bench"


def main():
    what = sys.argv[1]
    load_dotenv(ROOT / ".env", override=True)
    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    user = api.whoami()["name"]
    if what == "model":
        repo, kind = f"{user}/knowwhen-phys", "model"
        cfg = json.loads((ADAPTER / "adapter_config.json").read_text())
        cfg["base_model_name_or_path"] = "Qwen/Qwen3.5-4B"  # Adaption writes togethercomputer/Qwen3.5-4B
        ops = [CommitOperationAdd("adapter_config.json", json.dumps(cfg, indent=2).encode()),
               CommitOperationAdd("adapter_model.safetensors", str(ADAPTER / "adapter_model.safetensors")),
               CommitOperationAdd("README.md", str(ROOT / "docs/release/MODEL_CARD.md")),
               CommitOperationAdd("LICENSE", str(ROOT / "LICENSE"))]
        files = {f.rfilename for f in api.repo_info(repo).siblings}
        if "recalibration.json" in files:  # fitted for run 5 only, still under the tag sft-r5
            ops.append(CommitOperationDelete("recalibration.json"))
        tags = {t.name for t in api.list_repo_refs(repo).tags}
        if "sft-r5" not in tags:
            api.create_tag(repo, tag="sft-r5", tag_message="SFT run 5, the first release")
    elif what == "bench":
        repo, kind = f"{user}/knowwhen-phys-bench", "dataset"
        names = ["test_id.jsonl", "test_ood_params.jsonl", "test_ood_systems.jsonl", "manifest.json", "README.md"]
        ops = [CommitOperationAdd(n, str(BENCH / n)) for n in names]
    elif what == "space":
        repo, kind = f"{user}/knowwhen-phys-demo", "space"
        names = ["README.md", "index.html", "app.js", "sim.js", "data/examples.json", "data/metrics.json"]
        ops = [CommitOperationAdd(n, str(ROOT / "space" / n)) for n in names]
    else:
        sys.exit("usage: hf_publish.py model|bench|space")
    api.create_repo(repo, repo_type=kind, private=False, exist_ok=True, **({"space_sdk": "static"} if kind == "space" else {}))
    c = api.create_commit(repo, ops, repo_type=kind, commit_message="KnowWhen-Phys release")
    info = api.repo_info(repo, repo_type=kind)
    print(repo, kind, "private" if info.private else "public", c.oid,
          sorted(s.rfilename for s in info.siblings))


if __name__ == "__main__":
    main()

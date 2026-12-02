"""Upload a LoRA adapter to a PRIVATE Hugging Face repo (for Adaption warm starts).

    python scripts/hf_upload_adapter.py outputs/adapters/sft_r5 knowwhen-phys-sft-r5

Always creates the repo with private=True and refuses to upload into a repo
that is public. Only the adapter files are sent. Reads HF_TOKEN from .env.
"""
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
FILES = ["adapter_config.json", "adapter_model.safetensors"]


def main():
    src, name = Path(sys.argv[1]), sys.argv[2]
    load_dotenv(ROOT / ".env", override=True)
    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    repo = f"{api.whoami()['name']}/{name}"
    api.create_repo(repo, private=True, exist_ok=True)
    if not api.repo_info(repo).private:
        sys.exit(f"{repo} is public, not uploading")
    # Adaption adapters name their base as togethercomputer/Qwen3.5-4B, which a warm start cannot read
    cfg = json.loads((src / "adapter_config.json").read_text())
    cfg["base_model_name_or_path"] = "Qwen/Qwen3.5-4B"
    api.upload_file(path_or_fileobj=json.dumps(cfg, indent=2).encode(), path_in_repo="adapter_config.json", repo_id=repo,
                    commit_message="upload adapter_config.json")
    for f in FILES[1:]:
        api.upload_file(path_or_fileobj=str(src / f), path_in_repo=f, repo_id=repo,
                        commit_message=f"upload {f}")
    info = api.repo_info(repo)
    print(repo, "private" if info.private else "PUBLIC", info.sha)


if __name__ == "__main__":
    main()

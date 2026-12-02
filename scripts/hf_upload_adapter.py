"""Upload a LoRA adapter to a PRIVATE Hugging Face repo (for Adaption warm starts).

    python scripts/hf_upload_adapter.py outputs/adapters/sft_r5 knowwhen-phys-sft-r5

Always creates the repo with private=True and refuses to upload into a repo
that is public. Only the adapter files are sent. Reads HF_TOKEN from .env.
"""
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
    for f in FILES:
        api.upload_file(path_or_fileobj=str(src / f), path_in_repo=f, repo_id=repo,
                        commit_message=f"upload {f}")
    info = api.repo_info(repo)
    print(repo, "private" if info.private else "PUBLIC", info.sha)


if __name__ == "__main__":
    main()

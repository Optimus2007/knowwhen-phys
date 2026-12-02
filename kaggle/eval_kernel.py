"""Kaggle GPU kernel: run KnowWhen-Phys-Bench baselines with transformers.

RUNS below lists (model, mode, n per split, batch, shard[, adapter]). adapter
is the name of a folder anywhere under /kaggle/input that holds
adapter_config.json. With shard=True a
run is split across the GPUs with one process per GPU. With shard=False one
process holds the model across all GPUs (for models too big for one T4). Outputs land in
/kaggle/working/preds/<tag>/ and are downloaded with `kaggle kernels output`.
"""
import glob
import os
import shutil
import subprocess
import sys

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

RUNS = __RUNS__
MAX_TOKENS = __MAX_TOKENS__
SPLITS = []  # empty means the three test splits; ["val"] scores the validation split
SAMPLES = 1  # above 1: sampled answers per item (temperature 0.8) instead of greedy

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.1", "peft"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention"], check=False)
# peft refuses to build LoRA layers next to the old torchao in the Kaggle image; we do not use torchao
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)

kit = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/bench/manifest.json", recursive=True)[0]))
shutil.copytree(kit, "/kaggle/working/kit", dirs_exist_ok=True)
os.chdir("/kaggle/working/kit")
n_gpu = max(1, int(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")))
print("GPUs:", n_gpu, flush=True)

def find_adapter(name):
    hits = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
            if name.replace("_", "-") in p.replace("_", "-")]
    assert hits, f"adapter {name} not found under /kaggle/input"
    return hits[0]


failed = False
for run in RUNS:
    model, mode, n, batch, shard = run[:5]
    extra = ["--adapter", find_adapter(run[5])] if len(run) > 5 and run[5] else []
    extra += ["--splits", *SPLITS] if SPLITS else []
    extra += ["--samples", str(SAMPLES)] if SAMPLES > 1 else []
    procs = []
    if not shard:
        cmd = [sys.executable, "-m", "src.eval.run_hf", "--model", model, "--mode", mode, "--batch", str(batch),
               "--max-tokens", str(MAX_TOKENS), "--device-map", "auto", "--out", "/kaggle/working/preds"] + extra
        cmd += ["--n", str(n)] if n else []
        procs.append(subprocess.Popen(cmd))
    for g in range(n_gpu if shard else 0):
        cmd = [sys.executable, "-m", "src.eval.run_hf", "--model", model, "--mode", mode, "--batch", str(batch),
               "--max-tokens", str(MAX_TOKENS), "--shard", str(g), "--num-shards", str(n_gpu),
               "--out", "/kaggle/working/preds"] + extra + (["--n", str(n)] if n else [])
        procs.append(subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))))
    codes = [p.wait() for p in procs]
    print(model, mode, "exit codes", codes, flush=True)
    failed = failed or any(codes)
shutil.rmtree("/kaggle/working/kit")
sys.exit(1 if failed else 0)

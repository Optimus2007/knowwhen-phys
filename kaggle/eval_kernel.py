"""Kaggle GPU kernel: run KnowWhen-Phys-Bench baselines with transformers.

RUNS below lists (model, mode, n per split, batch, shard). With shard=True a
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

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.1"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention"], check=False)

kit = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/bench/manifest.json", recursive=True)[0]))
shutil.copytree(kit, "/kaggle/working/kit", dirs_exist_ok=True)
os.chdir("/kaggle/working/kit")
n_gpu = max(1, int(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")))
print("GPUs:", n_gpu, flush=True)

for model, mode, n, batch, shard in RUNS:
    procs = []
    if not shard:
        cmd = [sys.executable, "-m", "src.eval.run_hf", "--model", model, "--mode", mode, "--batch", str(batch),
               "--max-tokens", str(MAX_TOKENS), "--device-map", "auto", "--out", "/kaggle/working/preds"]
        cmd += ["--n", str(n)] if n else []
        procs.append(subprocess.Popen(cmd))
    for g in range(n_gpu if shard else 0):
        cmd = [sys.executable, "-m", "src.eval.run_hf", "--model", model, "--mode", mode, "--batch", str(batch),
               "--max-tokens", str(MAX_TOKENS), "--shard", str(g), "--num-shards", str(n_gpu),
               "--out", "/kaggle/working/preds"] + (["--n", str(n)] if n else [])
        procs.append(subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))))
    codes = [p.wait() for p in procs]
    print(model, mode, "exit codes", codes, flush=True)
shutil.rmtree("/kaggle/working/kit")

"""Diagnostic: load 26B-A4B in PyTorch only and report memory."""
import os
import sys
import time

os.environ.setdefault("PYTHONUTF8", "1")
sys.stdout.reconfigure(encoding="utf-8")

print("[probe] starting", flush=True)

import psutil
p = psutil.Process()

def stat(label: str) -> None:
    rss = p.memory_info().rss / 1e9
    avail = psutil.virtual_memory().available / 1e9
    print(f"[{label}] RSS={rss:.1f}GB avail={avail:.1f}GB", flush=True)

stat("start")

print("[probe] loading config", flush=True)
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained("google/gemma-4-26B-A4B-it")
print(f"[cfg] model_type={cfg.model_type}", flush=True)
stat("after-cfg")

print("[probe] loading model with low_cpu_mem_usage=True ...", flush=True)
from transformers import AutoModelForImageTextToText
t0 = time.perf_counter()
m = AutoModelForImageTextToText.from_pretrained(
    "google/gemma-4-26B-A4B-it",
    low_cpu_mem_usage=True,
    torch_dtype="auto",
)
print(f"[load] done in {time.perf_counter()-t0:.1f}s", flush=True)
stat("after-load")
print("[done]", flush=True)

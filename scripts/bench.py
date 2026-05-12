"""Benchmark Gemma 4 OV models on multiple devices.

Loads each (model, device) combination, measures TTFT and TPS with a fixed
prompt, and prints a markdown table. Cache is reused across runs so subsequent
loads of the same combo are fast.
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")
sys.stdout.reconfigure(encoding="utf-8")

import openvino_genai as ov_genai

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = PROJECT_ROOT / "models"
CACHE_DIR = PROJECT_ROOT / "ov_cache"

PROMPT = "日本の四季について、各季節の特徴を1文ずつで簡潔に説明してください。"
MAX_TOKENS = 64
MIN_RESPONSE_LEN = 2

MODELS = {
    "e2b-int4": "gemma-4-E2B-it-int4-ov",
    "e2b-int8": "gemma-4-E2B-it-int8-ov",
    "e4b-int4": "gemma-4-E4B-it-int4-self-ov",
    "e4b-int8": "gemma-4-E4B-it-int8-ov",
}


def bench(model_alias: str, device: str) -> dict:
    model_dir = MODELS_ROOT / MODELS[model_alias]
    if not model_dir.exists():
        return {"error": "model not found"}

    properties: dict = {"CACHE_DIR": str(CACHE_DIR)}
    if device == "NPU":
        properties["NPUW_LLM_GENERATE_HINT"] = "BEST_PERF"

    print(f"  [load] {model_alias} on {device} ...", flush=True)
    t0 = time.perf_counter()
    try:
        pipe = ov_genai.VLMPipeline(str(model_dir), device, **properties)
    except Exception as exc:
        return {"error": f"load failed: {type(exc).__name__}: {str(exc)[:80]}"}
    t_load = time.perf_counter() - t0

    gc = ov_genai.GenerationConfig()
    gc.max_new_tokens = MAX_TOKENS
    gc.min_new_tokens = MIN_RESPONSE_LEN
    gc.do_sample = False

    state = {"first": None, "n": 0}

    def streamer(token: str) -> bool:
        if state["first"] is None:
            state["first"] = time.perf_counter()
        state["n"] += 1
        return False

    print(f"  [gen ] {model_alias} on {device} ...", flush=True)
    t1 = time.perf_counter()
    try:
        pipe.generate(PROMPT, generation_config=gc, streamer=streamer)
    except Exception as exc:
        return {"error": f"gen failed: {type(exc).__name__}: {str(exc)[:80]}"}
    t_end = time.perf_counter()

    if state["first"] is None:
        return {"error": "no tokens generated"}

    ttft = (state["first"] - t1) * 1000
    decode_time = t_end - state["first"]
    decode_tokens = max(state["n"] - 1, 1)
    tps = decode_tokens / decode_time if decode_time > 0 else float("inf")

    return {
        "load_s": t_load,
        "ttft_ms": ttft,
        "tps": tps,
        "tokens": state["n"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", nargs="+", default=["GPU", "CPU"],
                        choices=["NPU", "GPU", "CPU"])
    parser.add_argument("--models", nargs="+", default=list(MODELS.keys()),
                        choices=list(MODELS.keys()))
    args = parser.parse_args()

    results: dict[tuple[str, str], dict] = {}
    for model in args.models:
        for device in args.devices:
            print(f"\n=== {model} / {device} ===", flush=True)
            results[(model, device)] = bench(model, device)

    print("\n\n## Benchmark results (max_tokens=64, greedy)")
    print()
    print(f"| {'model':<10} | {'device':<6} | {'load':>8} | {'TTFT':>8} | {'TPS':>8} | note |")
    print(f"|{'-'*12}|{'-'*8}|{'-'*10}|{'-'*10}|{'-'*10}|------|")
    for (model, device), r in results.items():
        if "error" in r:
            print(f"| {model:<10} | {device:<6} | {'-':>8} | {'-':>8} | {'-':>8} | {r['error']} |")
        else:
            print(
                f"| {model:<10} | {device:<6} | "
                f"{r['load_s']:>6.1f} s | "
                f"{r['ttft_ms']:>6.0f} ms | "
                f"{r['tps']:>5.1f} t/s | "
                f"tok={r['tokens']} |"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())

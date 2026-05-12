"""Smoke test: Gemma 4 E4B int4 on Intel NPU via openvino_genai.VLMPipeline.

Usage:
    python scripts/npu_smoke_test.py [--device NPU|GPU|CPU] [--prompt "..."] [--max-tokens N]
"""

import argparse
import sys
import time
from pathlib import Path

import openvino_genai as ov_genai

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "gemma-4-E2B-it-int4-ov"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "ov_cache"
DEFAULT_PROMPT = "日本の四季について、各季節の特徴を1文ずつで簡潔に説明してください。"
# OpenVINO Issue #35222: NPU chunked decoder produces all-NaN at sequence length S=1.
# Workaround: force min_new_tokens >= 2 so the decoder is reshaped to S>=2.
MIN_RESPONSE_LEN = 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--device", default="NPU", choices=["NPU", "GPU", "CPU"])
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR,
                        help="OpenVINO compiled-model cache dir (skip with --no-cache)")
    parser.add_argument("--no-cache", action="store_true", help="Disable OV CACHE_DIR")
    parser.add_argument("--prop", action="append", default=[],
                        help="Extra device property KEY=VALUE (repeatable)")
    args = parser.parse_args()

    if not args.model_dir.exists():
        print(f"Model directory not found: {args.model_dir}", file=sys.stderr)
        return 1

    properties: dict = {}
    if not args.no_cache:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        properties["CACHE_DIR"] = str(args.cache_dir)
        print(f"[load] CACHE_DIR={args.cache_dir}")
    for kv in args.prop:
        if "=" not in kv:
            print(f"[warn] ignoring malformed --prop: {kv}", file=sys.stderr)
            continue
        k, v = kv.split("=", 1)
        properties[k.strip()] = v.strip()
        print(f"[load] prop {k.strip()}={v.strip()}")

    print(f"[load] device={args.device} model={args.model_dir}")
    t0 = time.perf_counter()
    pipe = ov_genai.VLMPipeline(str(args.model_dir), args.device, **properties)
    t_load = time.perf_counter() - t0
    print(f"[load] done in {t_load:.1f}s")

    gen_config = ov_genai.GenerationConfig()
    gen_config.max_new_tokens = args.max_tokens
    gen_config.min_new_tokens = MIN_RESPONSE_LEN
    gen_config.do_sample = False

    state = {"first_token_at": None, "tokens": 0, "started_at": None}

    def streamer(token: str) -> bool:
        now = time.perf_counter()
        if state["first_token_at"] is None:
            state["first_token_at"] = now
        state["tokens"] += 1
        sys.stdout.write(token)
        sys.stdout.flush()
        return False

    pipe.start_chat()
    print(f"\n[prompt] {args.prompt}")
    print("[output] ", end="", flush=True)

    state["started_at"] = time.perf_counter()
    result = pipe.generate(args.prompt, generation_config=gen_config, streamer=streamer)
    end = time.perf_counter()
    pipe.finish_chat()

    print()
    started = state["started_at"]
    first = state["first_token_at"]
    if first is None:
        print("[warn] no tokens streamed")
        return 2
    ttft = first - started
    decode_time = end - first
    decoded_tokens = max(state["tokens"] - 1, 1)
    tps = decoded_tokens / decode_time if decode_time > 0 else float("inf")
    print(f"[stats] ttft={ttft*1000:.0f}ms tps={tps:.1f} tok/s tokens={state['tokens']} total={end-started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

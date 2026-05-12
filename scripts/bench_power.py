"""Sustained-load benchmark for power measurement with HWiNFO.

Generic version: reads benchmark_models.json and iterates all
(model, quant, source, device) combinations whose IR exists on disk.

IR directory conventions:
  Self-converted:  models/<short_name>-<quant>-ov/
  Official OV IR:  models/official/<repo_owner>--<short_name>-<quant>-ov/

phases.json output contains time-stamped phases for analyze_power.py to
correlate with the HWiNFO CSV sensor log.

Usage:
    python scripts/bench_power.py --bench-config benchmark_models.json \\
        --duration 60 --idle-between 60 [--phases-out PATH | --phases-append PATH] \\
        [--only-alias ALIAS] [--quants int4 int8 fp16] [--sources self official] \\
        [--devices NPU GPU CPU]
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")
sys.stdout.reconfigure(encoding="utf-8")

import openvino_genai as ov_genai

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = PROJECT_ROOT / "models"
OFFICIAL_DIR = MODELS_ROOT / "official"
CACHE_DIR = PROJECT_ROOT / "ov_cache"

PROMPT = "日本の四季について、各季節の特徴を1文ずつで簡潔に説明してください。"
MIN_RESPONSE_LEN = 2

DEFAULT_QUANTS = ["int4", "int8", "fp16"]
DEFAULT_SOURCES = ["self", "official"]
DEFAULT_DEVICES = ["NPU", "GPU", "CPU"]


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def short_name(hf_repo: str) -> str:
    return hf_repo.split("/", 1)[-1]


def ir_dir_for(entry: dict, quant: str, source: str) -> Path:
    short = short_name(entry["hf_repo"])
    if source == "self":
        return MODELS_ROOT / f"{short}-{quant}-self-ov"
    else:  # official
        owner = entry["hf_repo"].split("/", 1)[0]
        return OFFICIAL_DIR / f"{owner}--{short}-{quant}-ov"


def build_pipe(model_dir: Path, device: str, pipeline_kind: str, properties: dict):
    """Build LLMPipeline or VLMPipeline based on pipeline_kind."""
    if pipeline_kind.upper() == "VLM":
        return ov_genai.VLMPipeline(str(model_dir), device, **properties)
    return ov_genai.LLMPipeline(str(model_dir), device, **properties)


def run_phase(pipe, target_seconds: float, max_tokens: int, pipeline_kind: str) -> dict:
    """Run repeated generations until target_seconds elapses."""
    gc = ov_genai.GenerationConfig()
    gc.max_new_tokens = max_tokens
    gc.min_new_tokens = MIN_RESPONSE_LEN
    gc.do_sample = False

    state = {"first": None, "n": 0}

    def streamer(token: str) -> bool:
        if state["first"] is None:
            state["first"] = time.perf_counter()
        state["n"] += 1
        return False

    start = time.perf_counter()
    deadline = start + target_seconds
    iter_count = 0
    total_tokens = 0
    while time.perf_counter() < deadline:
        state["first"] = None
        state["n"] = 0
        try:
            # Wrap each generation in start_chat/finish_chat to keep NPU stable
            pipe.start_chat()
            pipe.generate(PROMPT, generation_config=gc, streamer=streamer)
            pipe.finish_chat()
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
        iter_count += 1
        total_tokens += state["n"]
    elapsed = time.perf_counter() - start

    return {
        "iterations": iter_count,
        "total_tokens": total_tokens,
        "elapsed_s": elapsed,
        "tps": total_tokens / elapsed if elapsed > 0 else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-config", type=Path,
                        default=PROJECT_ROOT / "benchmark_models.json")
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--idle-between", type=float, default=60.0)
    parser.add_argument("--quants", nargs="+", default=DEFAULT_QUANTS,
                        choices=["int4", "int8", "fp16"])
    parser.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES,
                        choices=["self", "official"])
    parser.add_argument("--devices", nargs="+", default=DEFAULT_DEVICES,
                        choices=["NPU", "GPU", "CPU"])
    parser.add_argument("--only-alias", default=None,
                        help="Run only the entry with this alias (for per-model PS loop)")
    parser.add_argument("--phases-out", type=Path,
                        default=PROJECT_ROOT / "phases_bench.json",
                        help="Output (overwritten unless --phases-append given)")
    parser.add_argument("--phases-append", action="store_true",
                        help="Append to --phases-out instead of overwriting")
    args = parser.parse_args()

    master = json.loads(args.bench_config.read_text(encoding="utf-8"))
    if args.only_alias:
        master = [m for m in master if m["alias"] == args.only_alias]
        if not master:
            print(f"[error] alias not found: {args.only_alias}", file=sys.stderr)
            return 1

    # Load existing phases if appending
    phases: list[dict] = []
    if args.phases_append and args.phases_out.exists():
        try:
            phases = json.loads(args.phases_out.read_text(encoding="utf-8"))
        except Exception:
            phases = []

    print(f"[bench_power] start {now_iso()}", flush=True)
    print(f"[bench_power] duration={args.duration}s idle_between={args.idle_between}s "
          f"only_alias={args.only_alias} quants={args.quants} sources={args.sources} "
          f"devices={args.devices}", flush=True)

    # Initial idle baseline (only if not appending or empty)
    if not phases:
        baseline_start = now_iso()
        print(f"[idle ] baseline {args.idle_between}s ...", flush=True)
        time.sleep(args.idle_between)
        phases.append({
            "phase": "idle_baseline",
            "model": None, "device": None,
            "start": baseline_start,
            "end": now_iso(),
        })

    for entry in master:
        alias = entry["alias"]
        pipeline_kind = entry.get("pipeline", "LLM")
        can_self = entry.get("self_convert", True)
        for quant in args.quants:
            for source in args.sources:
                if source == "self" and not can_self:
                    continue
                model_dir = ir_dir_for(entry, quant, source)
                if not model_dir.exists():
                    continue

                for device in args.devices:
                    full_alias = f"{alias}-{quant}-{source}"
                    print(f"\n=== {full_alias} / {device} ===", flush=True)

                    properties: dict = {"CACHE_DIR": str(CACHE_DIR)}
                    # No model-specific tuning (NPUW_LLM_GENERATE_HINT=BEST_PERF
                    # removed for generic benchmark)

                    print(f"  [load ] {now_iso()}", flush=True)
                    try:
                        pipe = build_pipe(model_dir, device, pipeline_kind, properties)
                    except Exception as exc:
                        msg = f"{type(exc).__name__}: {str(exc)[:120]}"
                        print(f"  [error] load failed: {msg}", flush=True)
                        phases.append({
                            "phase": "error",
                            "model": full_alias, "device": device,
                            "pipeline": pipeline_kind,
                            "error": msg,
                            "start": now_iso(),
                            "end": now_iso(),
                        })
                        continue
                    print(f"  [ready] {now_iso()}", flush=True)

                    phase_start = now_iso()
                    print(f"  [run  ] {phase_start} (sustained {args.duration}s) ...", flush=True)
                    result = run_phase(pipe, args.duration, args.max_tokens, pipeline_kind)
                    phase_end = now_iso()
                    print(f"  [done ] {phase_end}", flush=True)
                    print(f"  [stats] iters={result.get('iterations', '-')} "
                          f"tokens={result.get('total_tokens', '-')} "
                          f"tps={result.get('tps', 0):.1f}", flush=True)

                    phases.append({
                        "phase": "load",
                        "model": full_alias, "device": device,
                        "pipeline": pipeline_kind,
                        "start": phase_start,
                        "end": phase_end,
                        **result,
                    })
                    del pipe

                    print(f"  [idle ] {args.idle_between}s gap ...", flush=True)
                    idle_start = now_iso()
                    time.sleep(args.idle_between)
                    phases.append({
                        "phase": "idle",
                        "model": full_alias, "device": device,
                        "start": idle_start,
                        "end": now_iso(),
                    })

    args.phases_out.write_text(json.dumps(phases, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[bench_power] phases written to {args.phases_out}", flush=True)
    print(f"[bench_power] end {now_iso()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

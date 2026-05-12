"""OpenAI-compatible REST server for Gemma 4 on Intel NPU via openvino_genai.

Endpoints:
    GET  /health
    GET  /v1/models
    POST /v1/chat/completions   (supports stream=True via SSE)

CLI usage (overrides env vars):
    python -m server.main --model e2b-int4|e2b-int8|e4b-int4|e4b-int8 --device NPU|GPU|CPU [...]

Environment variables (used when CLI flag is omitted):
    OV_MODEL_PATH   default: ./models/gemma-4-E4B-it-int4-self-ov
    OV_DEVICE       default: NPU
    OV_MODEL_NAME   default: gemma-4-e4b-it-int4
    OV_HOST         default: 127.0.0.1
    OV_PORT         default: 8000
    OV_CACHE_DIR    default: ./ov_cache  (set "" to disable)
"""

import asyncio
import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, Literal

os.environ.setdefault("PYTHONUTF8", "1")

import openvino_genai as ov_genai
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = PROJECT_ROOT / "models"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "ov_cache"
DEFAULT_MODEL = "e4b-int4"

# Model aliases → (model dir name, default model_name for /v1/models)
MODEL_MAP: dict[str, tuple[str, str]] = {
    "e2b-int4": ("gemma-4-E2B-it-int4-self-ov",  "gemma-4-e2b-it-int4"),
    "e2b-int8": ("gemma-4-E2B-it-int8-self-ov",  "gemma-4-e2b-it-int8"),
    "e4b-int4": ("gemma-4-E4B-it-int4-self-ov",  "gemma-4-e4b-it-int4"),
    "e4b-int8": ("gemma-4-E4B-it-int8-self-ov",  "gemma-4-e4b-it-int8"),
}

DEFAULT_MODEL_PATH = MODELS_ROOT / MODEL_MAP[DEFAULT_MODEL][0]
MODEL_PATH = Path(os.environ.get("OV_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
DEVICE = os.environ.get("OV_DEVICE", "NPU")
MODEL_NAME = os.environ.get("OV_MODEL_NAME", MODEL_MAP[DEFAULT_MODEL][1])
HOST = os.environ.get("OV_HOST", "127.0.0.1")
PORT = int(os.environ.get("OV_PORT", "8000"))
CACHE_DIR = os.environ.get("OV_CACHE_DIR", str(DEFAULT_CACHE_DIR))


def _model_to_path(name: str) -> Path:
    return MODELS_ROOT / MODEL_MAP[name][0]


def _print_models() -> None:
    print(f"{'model':<12} {'directory':<35} status")
    print("-" * 65)
    for alias, (dirname, _) in MODEL_MAP.items():
        path = MODELS_ROOT / dirname
        if path.exists():
            size_gb = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024**3)
            status = f"available ({size_gb:.1f} GB)"
        else:
            status = "not present"
        default_marker = "  ← default" if alias == DEFAULT_MODEL else ""
        print(f"{alias:<12} {dirname:<35} {status}{default_marker}")

# OpenVINO Issue #35222: NPU chunked decoder produces all-NaN at S=1.
MIN_RESPONSE_LEN = 2

STREAM_SENTINEL = object()


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_NAME
    messages: list[ChatMessage]
    max_tokens: int | None = Field(default=512, ge=MIN_RESPONSE_LEN)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    stream: bool = False
    stop: list[str] | str | None = None


class _State:
    pipe: ov_genai.VLMPipeline | None = None
    tokenizer: Any = None
    lock: threading.Lock = threading.Lock()


state = _State()


def _build_gen_config(req: ChatCompletionRequest) -> ov_genai.GenerationConfig:
    gc = ov_genai.GenerationConfig()
    gc.max_new_tokens = max(req.max_tokens or 512, MIN_RESPONSE_LEN)
    gc.min_new_tokens = MIN_RESPONSE_LEN
    if req.temperature == 0.0:
        gc.do_sample = False
    else:
        gc.do_sample = True
        gc.temperature = req.temperature
        gc.top_p = req.top_p
    if req.stop:
        stops = [req.stop] if isinstance(req.stop, str) else list(req.stop)
        gc.stop_strings = set(stops)
        gc.include_stop_str_in_output = False
    return gc


def _render_prompt(messages: Iterable[ChatMessage]) -> str:
    msgs = [{"role": m.role, "content": m.content} for m in messages]
    return state.tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )


def _generate_blocking(prompt: str, gc: ov_genai.GenerationConfig) -> str:
    with state.lock:
        result = state.pipe.generate(prompt, generation_config=gc)
    return str(result)


def _completion_response(text: str, req: ChatCompletionRequest) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
    }


def _chunk(req_id: str, model: str, delta: dict[str, Any], finish_reason: str | None) -> str:
    payload = {
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model directory not found: {MODEL_PATH}")
    properties: dict = {}
    if CACHE_DIR:
        Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
        properties["CACHE_DIR"] = CACHE_DIR
        print(f"[startup] CACHE_DIR={CACHE_DIR}")
    if DEVICE == "NPU":
        # ~1.85x decode TPS vs default on Gemma 4 E2B int4
        properties["NPUW_LLM_GENERATE_HINT"] = "BEST_PERF"
    print(f"[startup] loading {MODEL_PATH} on {DEVICE} (first load on NPU may take ~6 min; cached subsequent loads are seconds)")
    t0 = time.perf_counter()
    state.pipe = ov_genai.VLMPipeline(str(MODEL_PATH), DEVICE, **properties)
    state.tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    print(f"[startup] loaded in {time.perf_counter()-t0:.1f}s. listening on http://{HOST}:{PORT}")
    yield
    state.pipe = None


app = FastAPI(lifespan=lifespan, title="gemma4-npu", version="0.1.0")


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE, "loaded": state.pipe is not None}


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "local"}],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    if state.pipe is None:
        raise HTTPException(503, "pipeline not loaded")
    prompt = _render_prompt(req.messages)
    gc = _build_gen_config(req)

    if not req.stream:
        text = _generate_blocking(prompt, gc)
        return _completion_response(text, req)

    req_id = f"chatcmpl-{uuid.uuid4().hex}"

    async def event_stream() -> AsyncIterator[str]:
        yield _chunk(req_id, req.model, {"role": "assistant"}, None)

        loop = asyncio.get_running_loop()
        aq: asyncio.Queue = asyncio.Queue()

        def streamer(token: str) -> bool:
            loop.call_soon_threadsafe(aq.put_nowait, token)
            return False

        def worker() -> None:
            try:
                with state.lock:
                    state.pipe.generate(prompt, generation_config=gc, streamer=streamer)
                loop.call_soon_threadsafe(aq.put_nowait, STREAM_SENTINEL)
            except Exception as exc:
                loop.call_soon_threadsafe(aq.put_nowait, ("__error__", repr(exc)))

        threading.Thread(target=worker, daemon=True).start()

        while True:
            item = await aq.get()
            if item is STREAM_SENTINEL:
                break
            if isinstance(item, tuple) and item and item[0] == "__error__":
                err = {"error": {"message": item[1], "type": "internal_error"}}
                yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
                return
            yield _chunk(req_id, req.model, {"content": item}, None)

        yield _chunk(req_id, req.model, {}, "stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def run() -> None:
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("--list", action="store_true",
                        help="List all known models with availability and exit")
    parser.add_argument("--model", choices=list(MODEL_MAP.keys()), default=None,
                        help=f"Model shortcut (default: {DEFAULT_MODEL}, see --list for choices)")
    parser.add_argument("--model-path", type=Path, default=None,
                        help="Explicit model dir; overrides --model and OV_MODEL_PATH")
    parser.add_argument("--device", choices=["NPU", "GPU", "CPU"], default=None,
                        help="Inference device (default: NPU or OV_DEVICE)")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--model-name", default=None,
                        help="Identifier returned in /v1/models and chat completion responses")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--no-cache", action="store_true", help="Disable OV CACHE_DIR")
    args = parser.parse_args()

    if args.list:
        _print_models()
        return

    global MODEL_PATH, DEVICE, MODEL_NAME, HOST, PORT, CACHE_DIR
    if args.model_path is not None:
        MODEL_PATH = args.model_path
    elif args.model is not None:
        MODEL_PATH = _model_to_path(args.model)
    if args.device is not None:
        DEVICE = args.device
    if args.host is not None:
        HOST = args.host
    if args.port is not None:
        PORT = args.port
    if args.model_name is not None:
        MODEL_NAME = args.model_name
    elif args.model is not None:
        MODEL_NAME = MODEL_MAP[args.model][1]
    if args.no_cache:
        CACHE_DIR = ""
    elif args.cache_dir is not None:
        CACHE_DIR = str(args.cache_dir)

    print(f"[config] model={MODEL_PATH} device={DEVICE} name={MODEL_NAME}")
    uvicorn.run("server.main:app", host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    run()

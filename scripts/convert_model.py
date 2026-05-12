"""Convert HuggingFace LLM/VLM to OpenVINO IR for OV inference.

Generalized version: handles multiple model families.

- Applies the kv_shared_layer_index monkey-patch (Gemma 4 only, no-op for others).
- Detects task from --pipeline (LLM => text-generation-with-past, VLM => image-text-to-text).
- INT4 / INT8 / FP16 weight formats supported with unified parameters.
- Manual openvino_tokenizer.xml generation if optimum-cli didn't emit it.

Usage:
    python scripts/convert_model.py --model-id MODEL --weight-format int4|int8|fp16 [--pipeline LLM|VLM] [--out DIR]
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")

# --- Gemma 4 monkey-patch (applied unconditionally, no-op for non-gemma4 models) ---
try:
    import transformers.models.gemma4.modeling_gemma4 as _gemma4_mod

    _original_attn_init = _gemma4_mod.Gemma4TextAttention.__init__

    def _patched_attn_init(self, config, layer_idx):
        """Add `kv_shared_layer_index` for optimum-intel's patcher (Gemma 4)."""
        _original_attn_init(self, config, layer_idx)
        n = config.num_hidden_layers
        n_shared = getattr(config, "num_kv_shared_layers", 0)
        first_shared = n - n_shared
        prev = list(getattr(config, "layer_types", []))[:first_shared]
        last_sliding = max((i for i, t in enumerate(prev) if t == "sliding_attention"), default=-1)
        last_full = max((i for i, t in enumerate(prev) if t == "full_attention"), default=-1)
        if getattr(self, "is_kv_shared_layer", False):
            if self.layer_type == "sliding_attention":
                self.kv_shared_layer_index = last_sliding
            elif self.layer_type == "full_attention":
                self.kv_shared_layer_index = last_full
            else:
                self.kv_shared_layer_index = -1
        else:
            self.kv_shared_layer_index = -1

    _gemma4_mod.Gemma4TextAttention.__init__ = _patched_attn_init
except ImportError:
    # transformers doesn't have gemma4 module — fine, patch not needed
    pass


def export_ir(model_id: str, out_dir: Path, weight_format: str, group_size: int,
              pipeline: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    task = "image-text-to-text" if pipeline.upper() == "VLM" else "text-generation-with-past"
    argv = [
        "optimum-cli", "export", "openvino",
        "--model", model_id,
        "--task", task,
        "--weight-format", weight_format,
        "--trust-remote-code",
    ]
    # group-size / sym / ratio only apply to int4/int8 weight compression
    if weight_format in ("int4", "int8"):
        argv += [
            "--group-size", str(group_size),
            "--sym",
            "--ratio", "1.0",
        ]
    argv += [str(out_dir)]
    sys.argv = argv
    print(f"[convert] task={task} format={weight_format}", flush=True)
    from optimum.commands.optimum_cli import main as optimum_main
    optimum_main()


def ensure_tokenizer(model_id: str, out_dir: Path) -> None:
    """Ensure openvino_tokenizer.xml exists; generate manually if missing."""
    tok_path = out_dir / "openvino_tokenizer.xml"
    detok_path = out_dir / "openvino_detokenizer.xml"
    if tok_path.exists() and detok_path.exists():
        print(f"[tokenizer] already exists, skipping manual conversion")
        return

    print(f"[tokenizer] manual conversion (optimum-cli didn't emit OV tokenizer)")
    from openvino_tokenizers import convert_tokenizer
    from transformers import AutoTokenizer
    import openvino as ov

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    ov_tokenizer, ov_detokenizer = convert_tokenizer(tokenizer, with_detokenizer=True)
    ov.save_model(ov_tokenizer, str(tok_path))
    ov.save_model(ov_detokenizer, str(detok_path))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--weight-format", default="int4",
                        choices=["int4", "int8", "fp16", "fp32"])
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--pipeline", default="LLM", choices=["LLM", "VLM"],
                        help="LLM => text-generation-with-past, VLM => image-text-to-text")
    parser.add_argument("--out", type=Path, default=None,
                        help="Default: models/<short-name>-<weight-format>-ov")
    args = parser.parse_args()

    if args.out is None:
        short_name = args.model_id.split("/")[-1]
        args.out = (
            Path(__file__).resolve().parent.parent
            / "models"
            / f"{short_name}-{args.weight_format}-ov"
        )

    print(f"[convert] model={args.model_id} pipeline={args.pipeline} format={args.weight_format} -> {args.out}")
    print("[convert] step 1/2: export IR (optimum-cli)")
    export_ir(args.model_id, args.out, args.weight_format, args.group_size, args.pipeline)

    print("[convert] step 2/2: ensure OpenVINO tokenizer/detokenizer")
    ensure_tokenizer(args.model_id, args.out)

    print(f"[convert] done. files in: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

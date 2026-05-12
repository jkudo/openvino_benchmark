"""Step 0: pre-flight check of model download accessibility.

For each entry in benchmark_models.json, calls HfApi().repo_info(token=HF_TOKEN)
and classifies as:
  - accessible   : repo exists, token has access
  - gated_no_acc : repo exists but token cannot access (ToS not accepted)
  - not_found    : 404
  - error        : other (network, auth, etc.)

Also checks corresponding OpenVINO official IRs:
  OpenVINO/<short>-{int4,int8,fp16}-ov  (heuristic naming)

Outputs a Markdown table to stdout and (optionally) check_report.md.
No actual download performed.
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")
sys.stdout.reconfigure(encoding="utf-8")

from huggingface_hub import HfApi
from huggingface_hub.utils import (
    GatedRepoError, RepositoryNotFoundError,
)


def _short_name(repo_id: str) -> str:
    return repo_id.split("/", 1)[-1]


def _candidate_ov_repos(repo_id: str) -> list[str]:
    """Generate plausible OpenVINO public IR repo names."""
    short = _short_name(repo_id)
    return [
        f"OpenVINO/{short}-int4-ov",
        f"OpenVINO/{short}-int8-ov",
        f"OpenVINO/{short}-fp16-ov",
    ]


def _check_one(api: HfApi, repo_id: str) -> dict:
    try:
        info = api.repo_info(repo_id, files_metadata=True)
        total = sum((s.size or 0) for s in info.siblings) / (1024**3)
        return {"status": "accessible", "size_gb": round(total, 2),
                "gated": bool(info.gated)}
    except GatedRepoError:
        return {"status": "gated_no_acc", "size_gb": None, "gated": True}
    except RepositoryNotFoundError:
        return {"status": "not_found", "size_gb": None, "gated": False}
    except Exception as exc:
        return {"status": "error", "size_gb": None, "gated": False,
                "error": f"{type(exc).__name__}: {str(exc)[:80]}"}


def _status_icon(s: str) -> str:
    return {"accessible": "OK", "gated_no_acc": "GATED",
            "not_found": "NA", "error": "ERR"}.get(s, "?")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parent.parent / "benchmark_models.json")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent.parent / "check_report.md")
    args = parser.parse_args()

    models = json.loads(args.config.read_text(encoding="utf-8"))
    api = HfApi()

    rows: list[dict] = []
    for m in models:
        repo = m["hf_repo"]
        print(f"  checking {repo} ...", file=sys.stderr, flush=True)
        base = _check_one(api, repo)
        ov_results = {}
        if not m.get("official_ir_only"):
            # Self-convert path: just check base availability, OV IRs are nice-to-have
            for ov_repo in _candidate_ov_repos(repo):
                print(f"    OV: {ov_repo} ...", file=sys.stderr, flush=True)
                ov_results[ov_repo.rsplit("-", 2)[1]] = _check_one(api, ov_repo)
        else:
            # Official-IR-only path: check IRs as the primary, base is informational
            for ov_repo in _candidate_ov_repos(repo):
                print(f"    OV: {ov_repo} ...", file=sys.stderr, flush=True)
                ov_results[ov_repo.rsplit("-", 2)[1]] = _check_one(api, ov_repo)
        rows.append({"meta": m, "base": base, "ov": ov_results})

    # Render
    lines: list[str] = []
    lines.append("# Step 0: モデルダウンロード可否事前チェック")
    lines.append("")
    lines.append("`huggingface_hub.HfApi().repo_info()` による事前確認 (実 DL なし)。")
    lines.append("")
    lines.append("- **OK**: アクセス可能")
    lines.append("- **GATED**: ToS 未受諾でアクセス不可、HF サイトで受諾が必要")
    lines.append("- **NA**: repo 自体が存在しない (404)")
    lines.append("- **ERR**: 他のエラー (network 等)")
    lines.append("")
    lines.append("| # | Alias | Family | HF Base | Size (GB) | OV int4 | OV int8 | OV fp16 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for idx, r in enumerate(rows, 1):
        m = r["meta"]
        b = r["base"]
        b_status = f"{_status_icon(b['status'])}" + (" (gated)" if b.get("gated") else "")
        size = f"{b['size_gb']:.1f}" if b.get("size_gb") is not None else "-"
        ov_int4 = _status_icon(r["ov"].get("int4", {}).get("status", "?"))
        ov_int8 = _status_icon(r["ov"].get("int8", {}).get("status", "?"))
        ov_fp16 = _status_icon(r["ov"].get("fp16", {}).get("status", "?"))
        lines.append(
            f"| {idx} | {m['alias']} | {m['family']} | {b_status} ({m['hf_repo']}) | {size} | {ov_int4} | {ov_int8} | {ov_fp16} |"
        )

    # Summary
    accessible = sum(1 for r in rows if r["base"]["status"] == "accessible")
    gated = sum(1 for r in rows if r["base"]["status"] == "gated_no_acc")
    not_found = sum(1 for r in rows if r["base"]["status"] == "not_found")
    ov_count = sum(
        1 for r in rows for q in ("int4", "int8", "fp16")
        if r["ov"].get(q, {}).get("status") == "accessible"
    )
    lines += [
        "",
        "## サマリ",
        "",
        f"- ベースモデル accessible: **{accessible} / {len(rows)}**",
        f"- ベースモデル GATED (ToS 未受諾): **{gated}**",
        f"- ベースモデル NOT FOUND: **{not_found}**",
        f"- OpenVINO 公式 IR 存在 (累計): **{ov_count}**",
    ]

    text = "\n".join(lines) + "\n"
    args.output.write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[check] report written to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

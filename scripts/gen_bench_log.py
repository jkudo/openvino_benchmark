"""Generate / update Benchmark_log.md from all Benchmark/<alias>/phases.json.

Scans Benchmark/*/phases.json and produces a progress log with:
  - Overall progress summary
  - Per-model TPS matrix (variant × device)
  - Errors and skip reasons
  - Last update timestamp

Strips the directory's alias prefix from model name when present, so
both new-style (tinyllama-1.1b-int4-self) and old-style (e2b-int4) entries
render cleanly.

Usage:
    python scripts/gen_bench_log.py [--root <project_root>] [--out Benchmark_log.md]
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")
sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT_DEFAULT = Path(__file__).resolve().parent.parent

DEVICES = ["NPU", "GPU", "CPU"]


def variant_of(model_name: str, alias: str) -> str:
    """Strip alias prefix; if it doesn't match, return model_name as-is."""
    if model_name.startswith(alias + "-"):
        return model_name[len(alias) + 1:]
    return model_name


def load_phases(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def summarize_model(alias: str, phases: list[dict]) -> dict:
    loads = [p for p in phases if p.get("phase") == "load" and p.get("model")]
    error_phases = [p for p in phases if p.get("phase") == "error"]
    ok = sum(1 for p in loads if (p.get("tps") or 0) > 0)
    err = sum(1 for p in loads if p.get("error")) + len(error_phases)
    total = len(loads) + len(error_phases)

    matrix: dict[tuple[str, str], dict] = {}
    variants: list[str] = []
    seen = set()
    for p in loads + error_phases:
        v = variant_of(p.get("model", ""), alias)
        d = p.get("device", "")
        if v not in seen:
            seen.add(v)
            variants.append(v)
        matrix[(v, d)] = p

    return {"total": total, "ok": ok, "err": err, "matrix": matrix, "variants": variants}


def fmt_cell(entry: dict | None) -> str:
    if entry is None:
        return "—"
    if entry.get("error") or entry.get("phase") == "error":
        msg = (entry.get("error") or "")[:30]
        return f"❌ {msg}"
    tps = entry.get("tps")
    if tps is None or tps <= 0:
        return "—"
    return f"{tps:.1f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT_DEFAULT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    if args.out is None:
        args.out = args.root / "Benchmark_log.md"
    if args.config is None:
        args.config = args.root / "benchmark_models.json"

    config_models: list[dict] = []
    if args.config.exists():
        try:
            config_models = json.loads(args.config.read_text(encoding="utf-8"))
        except Exception:
            pass

    bench_root = args.root / "Benchmark"
    if not bench_root.exists():
        print(f"[error] {bench_root} not found", file=sys.stderr)
        return 1

    alias_dirs = sorted([d for d in bench_root.iterdir() if d.is_dir()])
    existing_aliases = {d.name for d in alias_dirs}
    summaries: dict[str, dict] = {}
    pending: set[str] = set()

    # 1. Walk dirs that exist
    for d in alias_dirs:
        phases_path = d / "phases.json"
        phases = load_phases(phases_path) if phases_path.exists() else []
        summaries[d.name] = summarize_model(d.name, phases)

    # 2. Add config-listed aliases that haven't run yet
    for m in config_models:
        a = m.get("alias")
        if not a:
            continue
        if a not in summaries:
            summaries[a] = {"total": 0, "ok": 0, "err": 0, "matrix": {}, "variants": []}
            pending.add(a)

    # Order: config first, then anything extra (gemma-4 etc.)
    ordered: list[str] = []
    seen: set[str] = set()
    for m in config_models:
        a = m.get("alias")
        if a and a in summaries:
            ordered.append(a); seen.add(a)
    for a in summaries:
        if a not in seen:
            ordered.append(a)

    # Metadata lookup for config entries (used in summary table)
    config_lookup = {m.get("alias"): m for m in config_models if m.get("alias")}

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = []
    lines.append("# Benchmark 進捗ログ")
    lines.append("")
    lines.append(f"更新: {now}")
    lines.append("")

    total_ok = sum(s["ok"] for s in summaries.values())
    total_err = sum(s["err"] for s in summaries.values())
    total = sum(s["total"] for s in summaries.values())
    n_done = sum(1 for a, s in summaries.items() if s["ok"] > 0 and a not in pending)
    n_pending = len(pending)
    n_partial = sum(1 for s in summaries.values() if s["ok"] > 0 and s["err"] > 0)
    lines += [
        f"- 計画モデル数: **{len(ordered)}** (config: {len(config_models)}, extra: {len(ordered) - len(config_models)})",
        f"- 完了: **{n_done}**  / 部分成功: {n_partial}  / 未テスト: **{n_pending}**",
        f"- 成功 phase: **{total_ok}**  エラー phase: **{total_err}**  合計 phase: {total}",
        "",
    ]

    lines.append("## モデル一覧サマリ")
    lines.append("")
    lines.append("| # | Alias | Size | Family | OK / Err / Total | Status |")
    lines.append("|---|---|---|---|---|---|")
    for i, a in enumerate(ordered, 1):
        s = summaries[a]
        meta = config_lookup.get(a, {})
        size = meta.get("size", "-")
        family = meta.get("family", "-")
        if a in pending:
            status = "⏳ 未テスト"
        elif s["err"] > 0 and s["ok"] == 0:
            status = "❌ 失敗"
        elif s["err"] > 0:
            status = "⚠️ partial"
        elif s["ok"] > 0:
            status = "✅ 完了"
        else:
            status = "🔄 実行中"
        lines.append(f"| {i} | {a} | {size} | {family} | {s['ok']} / {s['err']} / {s['total']} | {status} |")
    lines.append("")

    for a in ordered:
        s = summaries[a]
        if not s["matrix"]:
            continue
        lines.append(f"## {a}")
        lines.append("")
        lines.append(f"OK={s['ok']}  Err={s['err']}  Total={s['total']}")
        lines.append("")
        lines.append("### TPS (tokens / second)")
        lines.append("")
        lines.append("| variant | " + " | ".join(DEVICES) + " |")
        lines.append("|" + "|".join(["---"] * (len(DEVICES) + 1)) + "|")
        for v in s["variants"]:
            cells = [fmt_cell(s["matrix"].get((v, d))) for d in DEVICES]
            lines.append(f"| {v} | " + " | ".join(cells) + " |")
        lines.append("")

    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[gen_bench_log] wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

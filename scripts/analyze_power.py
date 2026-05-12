"""Analyze HWiNFO CSV log + phases.json to compute average power per phase.

Designed for HWiNFO Japanese locale on Lunar Lake (NPU power not exposed
directly; estimated as residual = system - IA - GT - DRAM - SA).

Usage:
    python scripts/analyze_power.py --csv hwinfo.csv --phases phases.json
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

# Sensor name fragments → friendly key (case-insensitive substring match).
# Japanese HWiNFO 8.x on Lunar Lake.
SENSOR_HINTS = {
    "ia_w":     ["IA コア電力", "IA Cores Power"],
    "gt_w":     ["GT コア電力", "GT Cores Power"],
    "igpu_w":   ["IGPU 電力", "iGPU Power"],
    "dram_w":   ["総 DRAM 電力", "DRAM Power"],
    "sa_w":     ["システム エージェント電力", "System Agent Power"],
    "pkg_w":    ["CPU パッケージ電力", "CPU Package Power"],
    "sys_w":    ["総システム電力", "Total System Power"],
    # NPU has no direct power sensor on Lunar Lake → residual computed.
    "npu_util": ["NPU 総使用率", "NPU Total Utilization"],
}


def parse_hwinfo_datetime(date_str: str, time_str: str) -> datetime | None:
    """HWiNFO date '10.5.2026' (D.M.YYYY) + time '22:44:35.148'."""
    date_str = date_str.strip().lstrip("﻿")
    time_str = time_str.strip()
    for date_fmt in ("%d.%m.%Y", "%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y"):
        for time_fmt in ("%H:%M:%S.%f", "%H:%M:%S"):
            try:
                return datetime.strptime(f"{date_str} {time_str}", f"{date_fmt} {time_fmt}")
            except ValueError:
                continue
    return None


def parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=None)


def load_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    raw = path.read_bytes()
    # HWiNFO writes UTF-8 BOM but may include stray non-UTF8 bytes (CP932 fallback
    # for some sensor names). Use replace to keep parsing the CSV grid intact.
    text = raw.decode("utf-8-sig", errors="replace")
    rows = list(csv.reader(text.splitlines()))
    if not rows:
        raise RuntimeError("empty CSV")
    return rows[0], rows[1:]


def find_sensor_columns(header: list[str]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for key, hints in SENSOR_HINTS.items():
        for col_idx, col_name in enumerate(header):
            for hint in hints:
                if hint.lower() in col_name.lower():
                    mapping[key] = col_idx
                    break
            if key in mapping:
                break
    return mapping


def slice_csv(rows: list[list[str]], date_col: int, time_col: int,
              start: datetime, end: datetime) -> list[list[str]]:
    out = []
    for row in rows:
        if max(date_col, time_col) >= len(row):
            continue
        ts = parse_hwinfo_datetime(row[date_col], row[time_col])
        if ts is None:
            continue
        if start <= ts <= end:
            out.append(row)
    return out


def avg_column(rows: list[list[str]], col: int) -> float | None:
    vals = []
    for row in rows:
        if col >= len(row):
            continue
        try:
            v = float(row[col].replace(",", ""))
            vals.append(v)
        except (ValueError, IndexError):
            continue
    return sum(vals) / len(vals) if vals else None


def fmt(v: float | None, suffix: str = "W", prec: int = 2) -> str:
    return f"{v:.{prec}f}{suffix}" if v is not None else "-"


def load_merged(csv_paths: list[Path], phases_paths: list[Path]):
    """Load multiple CSVs (concat rows) and multiple phases JSON (last-wins)."""
    header = None
    rows_all: list[list[str]] = []
    for p in csv_paths:
        h, r = load_csv(p)
        if header is None:
            header = h
        rows_all.extend(r)

    phases_dict: dict[tuple[str | None, str | None, str | None], dict] = {}
    for p in phases_paths:
        for ph in json.loads(p.read_text(encoding="utf-8")):
            key = (ph.get("phase"), ph.get("model"), ph.get("device"))
            phases_dict[key] = ph
    return header, rows_all, list(phases_dict.values())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, nargs="+", required=True,
                        help="One or more HWiNFO CSV files (concatenated)")
    parser.add_argument("--phases", type=Path, nargs="+", required=True,
                        help="One or more phases.json files (last-wins on (phase,model,device))")
    parser.add_argument("--date-col", type=int, default=0)
    parser.add_argument("--time-col", type=int, default=1)
    args = parser.parse_args()

    header, rows, phases = load_merged(args.csv, args.phases)
    print(f"[csv] {len(rows)} rows, {len(header)} columns from {len(args.csv)} file(s)",
          file=sys.stderr)

    sensors = find_sensor_columns(header)
    print(f"[csv] mapped sensors:", file=sys.stderr)
    for k, c in sensors.items():
        print(f"  {k:10s} -> col {c}: {header[c]}", file=sys.stderr)
    if not sensors:
        print("ERROR: no sensors matched.", file=sys.stderr)
        return 1

    cols = ["phase", "model/device", "TPS",
            "Sys", "Pkg", "IA", "GT/iGPU", "DRAM", "NPU(est)",
            "NPU%", "J/token (Sys)"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join(["---"] * len(cols)) + "|")

    for ph in phases:
        if ph["phase"] == "error":
            print(f"| error | {ph.get('model','-')}/{ph.get('device','-')} "
                  f"| - | - | - | - | - | - | - | - | {ph.get('error','')[:50]} |")
            continue

        try:
            t0 = parse_iso(ph["start"])
            t1 = parse_iso(ph["end"])
        except (KeyError, ValueError):
            continue

        slice_ = slice_csv(rows, args.date_col, args.time_col, t0, t1)
        label = (f"{ph.get('model','-')}/{ph.get('device','-')}"
                 if ph.get("model") else ph["phase"])
        if not slice_:
            print(f"| {ph['phase']} | {label} | - | - | - | - | - | - | - | - | (no CSV) |")
            continue

        # Per-component averages (W)
        ia = avg_column(slice_, sensors["ia_w"])     if "ia_w"   in sensors else None
        # Use IGPU 電力 if available, else GT コア電力
        gt = (avg_column(slice_, sensors["igpu_w"]) if "igpu_w" in sensors else None) \
             or (avg_column(slice_, sensors["gt_w"]) if "gt_w" in sensors else None)
        dram = avg_column(slice_, sensors["dram_w"]) if "dram_w" in sensors else None
        sa   = avg_column(slice_, sensors["sa_w"])   if "sa_w"   in sensors else None
        pkg  = avg_column(slice_, sensors["pkg_w"])  if "pkg_w"  in sensors else None
        sys_ = avg_column(slice_, sensors["sys_w"])  if "sys_w"  in sensors else None

        # NPU residual: total system - explicitly accounted parts
        npu = None
        if sys_ is not None:
            sub = sum(x for x in (ia, gt, dram, sa) if x is not None)
            npu = max(sys_ - sub, 0.0)

        npu_util = avg_column(slice_, sensors["npu_util"]) if "npu_util" in sensors else None

        tps = ph.get("tps")
        # J/token = avg system W * (seconds/token) = sys_w / tps
        j_per_tok = (sys_ / tps) if (sys_ and tps and tps > 0) else None
        tps_s = f"{tps:.1f}" if tps is not None else "-"

        print(f"| {ph['phase']} | {label} | {tps_s} "
              f"| {fmt(sys_)} | {fmt(pkg)} | {fmt(ia)} | {fmt(gt)} "
              f"| {fmt(dram)} | {fmt(npu)} | {fmt(npu_util, '%', 1)} "
              f"| {fmt(j_per_tok, 'J', 2)} |")

    return 0


if __name__ == "__main__":
    sys.exit(main())

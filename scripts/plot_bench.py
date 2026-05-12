"""Generate bar charts from phases_bench.json + HWiNFO CSV.

Reads benchmark entries that have the alias format `<base>-<quant>-<source>` and
groups them by quant. For each quant ∈ {int4, int8, fp16}, produces:

  - charts/bench_tps_<quant>.png         decode throughput per (model, device)
  - charts/bench_efficiency_<quant>.png  J/token (log scale)
  - charts/bench_power_<quant>.png       average system power (W)

Self-converted IRs and official IRs are shown side by side as adjacent bars.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_power import (  # type: ignore  # noqa: E402
    avg_column, find_sensor_columns, load_merged, parse_iso, slice_csv,
)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHARTS_DIR = PROJECT_ROOT / "charts"

DEVICES_ORDER = ["NPU", "GPU", "CPU"]
DEVICE_COLORS = {"NPU": "#7C3AED", "GPU": "#0EA5E9", "CPU": "#6B7280"}
SOURCE_HATCH = {"self": "", "official": "//"}


def split_alias(full: str) -> tuple[str, str, str]:
    """`<base>-<quant>-<source>` → (base, quant, source). base may contain hyphens."""
    parts = full.rsplit("-", 2)
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    return full, "", ""


def collect(phases_paths: list[Path], csv_paths: list[Path]) -> dict[tuple, dict]:
    header, rows, phases = load_merged(csv_paths, phases_paths)
    sensors = find_sensor_columns(header)
    out: dict[tuple, dict] = {}  # key = (base, quant, source, device)
    for ph in phases:
        if ph.get("phase") != "load" or not ph.get("model"):
            continue
        tps = ph.get("tps")
        if tps is None or tps <= 0:
            continue
        try:
            t0 = parse_iso(ph["start"])
            t1 = parse_iso(ph["end"])
        except (KeyError, ValueError):
            continue
        sliced = slice_csv(rows, 0, 1, t0, t1)
        sys_w = avg_column(sliced, sensors["sys_w"]) if "sys_w" in sensors else None
        base, quant, source = split_alias(ph["model"])
        out[(base, quant, source, ph["device"])] = {
            "tps": tps, "sys_w": sys_w,
            "j_per_tok": (sys_w / tps) if (sys_w and tps > 0) else None,
        }
    return out


def plot_quant(data: dict, quant: str, metric: str, ylabel: str, title: str,
               out_path: Path, annotate_fmt: str = "{:.1f}", log: bool = False) -> bool:
    bases = sorted({k[0] for k in data.keys() if k[1] == quant})
    sources = sorted({k[2] for k in data.keys() if k[1] == quant})
    if not bases:
        return False

    n_bases = len(bases)
    n_devs = len(DEVICES_ORDER)
    n_srcs = len(sources)
    x = np.arange(n_bases)
    # bar width per (device, source) slot
    width = 0.85 / (n_devs * n_srcs)

    fig, ax = plt.subplots(figsize=(max(10, n_bases * 0.8), 5.5))
    for di, dev in enumerate(DEVICES_ORDER):
        for si, src in enumerate(sources):
            vals = []
            for base in bases:
                v = data.get((base, quant, src, dev), {}).get(metric)
                vals.append(v if (v is not None and v > 0) else 0)
            offset_idx = di * n_srcs + si
            offsets = x + (offset_idx - (n_devs * n_srcs - 1) / 2) * width
            label = f"{dev}" if si == 0 else None
            bars = ax.bar(offsets, vals, width,
                          color=DEVICE_COLORS[dev],
                          hatch=SOURCE_HATCH.get(src, ""),
                          edgecolor="white",
                          label=label)
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.annotate(annotate_fmt.format(v),
                                xy=(bar.get_x() + bar.get_width() / 2, v),
                                xytext=(0, 2), textcoords="offset points",
                                ha="center", va="bottom", fontsize=6, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(bases, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    # Legend: devices + source patterns
    handles = [plt.Rectangle((0, 0), 1, 1, color=DEVICE_COLORS[d]) for d in DEVICES_ORDER]
    src_handles = [plt.Rectangle((0, 0), 1, 1, facecolor="white",
                                  edgecolor="black", hatch=SOURCE_HATCH.get(s, ""))
                   for s in sources]
    ax.legend(handles + src_handles,
              DEVICES_ORDER + [f"src: {s}" for s in sources],
              ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--phases", type=Path, nargs="+",
                        default=[PROJECT_ROOT / "phases_bench.json"])
    parser.add_argument("--csv", type=Path, nargs="+",
                        default=[PROJECT_ROOT / "hwinfo_bench.csv"])
    args = parser.parse_args()

    for p in list(args.phases) + list(args.csv):
        if not p.exists():
            print(f"missing: {p}", file=sys.stderr)
            return 1

    CHARTS_DIR.mkdir(exist_ok=True)
    data = collect(args.phases, args.csv)
    print(f"[plot] data points: {len(data)}", file=sys.stderr)

    for quant in ("int4", "int8", "fp16"):
        if plot_quant(data, quant, "tps", "tokens / second",
                      f"Decode throughput ({quant}) — higher = better",
                      CHARTS_DIR / f"bench_tps_{quant}.png"):
            print(f"[plot] charts/bench_tps_{quant}.png")
        if plot_quant(data, quant, "j_per_tok", "joules / token (log)",
                      f"Energy efficiency ({quant}) — lower = better",
                      CHARTS_DIR / f"bench_efficiency_{quant}.png",
                      annotate_fmt="{:.2f}", log=True):
            print(f"[plot] charts/bench_efficiency_{quant}.png")
        if plot_quant(data, quant, "sys_w", "watts (system total)",
                      f"Avg system power ({quant})",
                      CHARTS_DIR / f"bench_power_{quant}.png"):
            print(f"[plot] charts/bench_power_{quant}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

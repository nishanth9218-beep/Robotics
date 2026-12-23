"""Generate log-scale latency histograms from cyclictest or tactile_rt_cell CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_cyclictest_hist(path: Path) -> tuple[np.ndarray, np.ndarray]:
    buckets = []
    counts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                buckets.append(int(parts[0]))
                counts.append(int(parts[1]))
    return np.array(buckets, dtype=np.int64), np.array(counts, dtype=np.int64)


def parse_cell_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    jitters_us = []
    computes_us = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            jitters_us.append(abs(float(row["wakeup_jitter_ns"])) * 1e-3)
            computes_us.append(float(row["compute_ns"]) * 1e-3)
    return np.array(jitters_us, dtype=np.float64), np.array(computes_us, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cyclictest-hist", type=Path, default=None)
    parser.add_argument("--cell-csv", type=Path, default=None)
    parser.add_argument("--title", type=str, default="1 kHz Control Loop Latency & Jitter Profile")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 2 if (args.cyclictest_hist and args.cell_csv) else 1, figsize=(12, 4.8))
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    ax_idx = 0
    if args.cyclictest_hist and args.cyclictest_hist.exists():
        ax = axes[ax_idx]
        ax_idx += 1
        b, c = parse_cyclictest_hist(args.cyclictest_hist)
        mask = c > 0
        ax.bar(b[mask], c[mask], width=0.85, color="#1f77b4", alpha=0.88, label="cyclictest wakeup latency")
        ax.axvline(30.0, color="#d62728", linestyle="--", linewidth=1.8, label="30 us RT target")
        ax.set_yscale("log")
        ax.set_xlabel("Wakeup Jitter (us)")
        ax.set_ylabel("Cycle Count (log)")
        ax.set_title("cyclictest Histogram (1 kHz)")
        ax.grid(True, alpha=0.3)
        ax.legend()

    if args.cell_csv and args.cell_csv.exists():
        ax = axes[ax_idx]
        jitters_us, computes_us = parse_cell_csv(args.cell_csv)
        p99_j = float(np.percentile(jitters_us, 99))
        max_j = float(np.max(jitters_us))
        p99_c = float(np.percentile(computes_us, 99))
        max_c = float(np.max(computes_us))

        ax.hist(jitters_us, bins=60, color="#2ca02c", alpha=0.75, label=f"|jitter| (p99={p99_j:.1f}us, max={max_j:.1f}us)")
        ax.hist(computes_us, bins=40, color="#ff7f0e", alpha=0.75, label=f"compute (p99={p99_c:.1f}us, max={max_c:.1f}us)")
        ax.axvline(30.0, color="#d62728", linestyle="--", linewidth=1.8, label="30 us jitter budget")
        ax.set_yscale("log")
        ax.set_xlabel("Latency (us)")
        ax.set_ylabel("Cycle Count (log)")
        ax.set_title("tactile_rt_cell 1 kHz Compute & Jitter")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(args.title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    plt.close(fig)
    print(f"Saved histogram to {args.out}")


if __name__ == "__main__":
    main()

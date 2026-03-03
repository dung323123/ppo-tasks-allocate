from __future__ import annotations

import argparse
import math
import os

import matplotlib.pyplot as plt
import pandas as pd

from train.path_utils import resolve_non_overwrite_path


PLOT_METRICS = [
    ("throughput_per_1000", True),
    ("mean_tardiness", False),
    ("p95_tardiness", False),
    ("avg_distance_per_job", False),
    ("congestion_rate", False),
    ("robot_utilization", True),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot MRTA evaluation metrics")
    parser.add_argument("--csv", type=str, default="results/metrics.csv")
    parser.add_argument("--out", type=str, default="results/summary.png")
    parser.add_argument("--allow-overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = resolve_non_overwrite_path(args.out, allow_overwrite=args.allow_overwrite)
    if out_path != args.out:
        print(f"Plot path exists; writing to {out_path} instead.")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # Keep literal method label "NA" instead of parsing it as missing value.
    df = pd.read_csv(args.csv, keep_default_na=False)
    if "method" not in df.columns:
        raise ValueError(f"CSV {args.csv} must contain a 'method' column")

    # Normalize method labels to avoid matplotlib categorical type errors
    # when CSV contains missing values or mixed types.
    df["method"] = df["method"].astype("string").fillna("").str.strip()
    df = df[df["method"] != ""].copy()
    if df.empty:
        raise ValueError(f"CSV {args.csv} has no valid rows after cleaning 'method' column")
    methods = df["method"].astype(str).tolist()

    ncols = 3
    nrows = int(math.ceil(len(PLOT_METRICS) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 7))
    axes = axes.flatten()

    for i, (metric, higher_is_better) in enumerate(PLOT_METRICS):
        ax = axes[i]
        mean_col = f"{metric}_mean"
        std_col = f"{metric}_std"
        if mean_col not in df.columns or std_col not in df.columns:
            raise ValueError(f"Missing required columns: {mean_col}, {std_col}")
        means = pd.to_numeric(df[mean_col], errors="coerce").fillna(0.0).values
        stds = pd.to_numeric(df[std_col], errors="coerce").fillna(0.0).values

        bars = ax.bar(methods, means, yerr=stds, capsize=4)
        ax.set_title(metric)
        ax.set_ylabel("value")

        best_idx = means.argmax() if higher_is_better else means.argmin()
        bars[best_idx].set_edgecolor("black")
        bars[best_idx].set_linewidth(2)

    for j in range(len(PLOT_METRICS), len(axes)):
        axes[j].axis("off")

    fig.suptitle("MRTA: PPO vs Heuristic Baselines", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill distance_per_time_unit into existing metrics and raw CSVs."
    )
    parser.add_argument(
        "--glob",
        dest="glob_pattern",
        default="results/runs/*/metrics*.csv",
        help="Glob for summary CSV files (raw files are skipped automatically).",
    )
    return parser.parse_args()


def process_summary(summary_path: Path) -> bool:
    if summary_path.name.endswith("_raw.csv"):
        return False

    raw_path = summary_path.with_name(summary_path.stem + "_raw.csv")
    if not raw_path.exists():
        return False

    raw_df = pd.read_csv(raw_path, keep_default_na=False)
    required = {"avg_distance_per_job", "jobs_done", "sim_time", "method"}
    if not required.issubset(raw_df.columns):
        return False
    raw_df["method"] = raw_df["method"].astype(str).str.strip().replace({"": "NA"}).str.upper()

    raw_df["distance_per_time_unit"] = (
        pd.to_numeric(raw_df["avg_distance_per_job"], errors="coerce").fillna(0.0)
        * pd.to_numeric(raw_df["jobs_done"], errors="coerce").fillna(0.0)
        / pd.to_numeric(raw_df["sim_time"], errors="coerce").replace(0, 1e-6).fillna(1e-6)
    )
    raw_df.to_csv(raw_path, index=False)

    summary_df = pd.read_csv(summary_path, keep_default_na=False)
    summary_df["method"] = summary_df["method"].astype(str).str.strip().replace({"": "NA"}).str.upper()
    agg = raw_df.groupby("method")["distance_per_time_unit"].agg(
        distance_per_time_unit_mean="mean",
        distance_per_time_unit_std=lambda s: s.std(ddof=0),
    )
    for col in ("distance_per_time_unit_mean", "distance_per_time_unit_std"):
        if col in summary_df.columns:
            summary_df = summary_df.drop(columns=[col])
    summary_df = summary_df.merge(agg, how="left", left_on="method", right_index=True)
    summary_df.to_csv(summary_path, index=False)
    return True


def main() -> None:
    args = parse_args()
    paths = sorted(Path(p) for p in glob.glob(args.glob_pattern))
    updated = 0
    for p in paths:
        if process_summary(p):
            updated += 1
            print(f"Updated: {p}")
    print(f"Done. Updated {updated} summary files.")


if __name__ == "__main__":
    main()

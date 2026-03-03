#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/tune_grid.sh [timesteps] [episodes]
# Example:
#   bash scripts/tune_grid.sh 80000 20

TIMESTEPS="${1:-80000}"
EPISODES="${2:-20}"
SEEDS="${SEEDS:-0 1 2 3 4}"
N_ENVS="${N_ENVS:-4}"
BASE_TAG="${BASE_TAG:-grid_$(date +%Y%m%d_%H%M%S)}"

# alpha,beta,gamma presets (lateness, distance, congestion)
# Includes a "fix distance" branch with higher beta.
CONFIGS=(
  "0.05,0.02,0.03"
  "0.08,0.03,0.03"
  "0.08,0.04,0.03"
  "0.08,0.05,0.03"
  "0.10,0.04,0.05"
)

echo "Start tuning grid: timesteps=${TIMESTEPS}, episodes=${EPISODES}, n_envs=${N_ENVS}"
echo "Seeds: ${SEEDS}"
echo "Base tag: ${BASE_TAG}"

for cfg in "${CONFIGS[@]}"; do
  IFS=',' read -r ALPHA BETA GAMMA <<< "${cfg}"
  SAFE_ALPHA="$(printf "%s" "${ALPHA}" | tr '.' 'p')"
  SAFE_BETA="$(printf "%s" "${BETA}" | tr '.' 'p')"
  SAFE_GAMMA="$(printf "%s" "${GAMMA}" | tr '.' 'p')"

  RUN_ID="${BASE_TAG}_a${SAFE_ALPHA}_b${SAFE_BETA}_g${SAFE_GAMMA}"
  RUN_DIR="results/runs/${RUN_ID}"
  MODEL_BASE="${RUN_DIR}/ppo_mrta"
  METRICS_CSV="${RUN_DIR}/metrics.csv"
  PLOT_PNG="${RUN_DIR}/summary.png"

  mkdir -p "${RUN_DIR}"
  echo ""
  echo "=== Running ${RUN_ID} ==="

  python -m train.train_ppo \
    --total-timesteps "${TIMESTEPS}" \
    --n-envs "${N_ENVS}" \
    --seed 0 \
    --model-path "${MODEL_BASE}" \
    --alpha-lateness "${ALPHA}" \
    --beta-distance "${BETA}" \
    --gamma-congestion "${GAMMA}"

  python -m train.evaluate \
    --model-path "${MODEL_BASE}.zip" \
    --episodes "${EPISODES}" \
    --seeds ${SEEDS} \
    --out-csv "${METRICS_CSV}" \
    --alpha-lateness "${ALPHA}" \
    --beta-distance "${BETA}" \
    --gamma-congestion "${GAMMA}"

  python -m viz.plot_results \
    --csv "${METRICS_CSV}" \
    --out "${PLOT_PNG}"

  echo "Finished ${RUN_ID}"
  echo "  metrics: ${METRICS_CSV}"
  echo "  plot:    ${PLOT_PNG}"
done

echo ""
echo "All tuning runs completed under results/runs/"

SUMMARY_CSV="results/runs/${BASE_TAG}_summary.csv"
python - <<PY
import glob
import os
import pandas as pd

base_tag = "${BASE_TAG}"
summary_csv = "${SUMMARY_CSV}"
pattern = f"results/runs/{base_tag}_*/metrics.csv"
paths = sorted(glob.glob(pattern))

rows = []
for p in paths:
    try:
        df = pd.read_csv(p)
    except Exception:
        continue
    if "method" not in df.columns:
        continue
    ppo = df[df["method"] == "PPO"]
    if ppo.empty:
        continue
    r = ppo.iloc[0].to_dict()
    r["run_dir"] = os.path.dirname(p)
    rows.append(r)

if not rows:
    print("No PPO metrics found to summarize.")
    raise SystemExit(0)

out = pd.DataFrame(rows)
keep_cols = [
    "run_dir",
    "throughput_per_1000_mean",
    "mean_tardiness_mean",
    "p95_tardiness_mean",
    "avg_distance_per_job_mean",
    "robot_utilization_mean",
]
keep_cols = [c for c in keep_cols if c in out.columns]
out = out[keep_cols].copy()
out = out.sort_values(
    by=[
        "throughput_per_1000_mean",
        "mean_tardiness_mean",
        "p95_tardiness_mean",
        "avg_distance_per_job_mean",
    ],
    ascending=[False, True, True, True],
)
out.to_csv(summary_csv, index=False)
print(f"Saved tuning summary: {summary_csv}")
print(out.to_string(index=False))

best_throughput = out.sort_values("throughput_per_1000_mean", ascending=False).iloc[0]
best_tardiness = out.sort_values("mean_tardiness_mean", ascending=True).iloc[0]
best_p95 = out.sort_values("p95_tardiness_mean", ascending=True).iloc[0]
print("")
print("Best by throughput:", best_throughput["run_dir"])
print("Best by mean tardiness:", best_tardiness["run_dir"])
print("Best by p95 tardiness:", best_p95["run_dir"])
PY

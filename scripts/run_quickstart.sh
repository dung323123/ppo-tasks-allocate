#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${1:-quick_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="results/runs/${RUN_ID}"
mkdir -p "${RUN_DIR}"

MODEL_BASE="${RUN_DIR}/ppo_mrta"
METRICS_CSV="${RUN_DIR}/metrics.csv"
PLOT_PNG="${RUN_DIR}/summary.png"

python -m train.train_ppo \
  --total-timesteps 20000 \
  --n-envs 2 \
  --seed 0 \
  --model-path "${MODEL_BASE}" \
  --alpha-lateness 0.05 \
  --beta-distance 0.02 \
  --gamma-congestion 0.03

python -m train.evaluate \
  --model-path "${MODEL_BASE}.zip" \
  --episodes 5 \
  --seeds 0 1 2 \
  --out-csv "${METRICS_CSV}" \
  --alpha-lateness 0.05 \
  --beta-distance 0.02 \
  --gamma-congestion 0.03

python -m viz.plot_results \
  --csv "${METRICS_CSV}" \
  --out "${PLOT_PNG}"

echo "Quickstart finished."
echo "Run directory: ${RUN_DIR}"
echo "Model: ${MODEL_BASE}.zip"
echo "Metrics: ${METRICS_CSV} and ${RUN_DIR}/metrics_raw.csv"
echo "Plot: ${PLOT_PNG}"

#!/usr/bin/env bash
set -euo pipefail

# Final evaluation for a selected tuned model.
# Usage:
#   bash scripts/eval_final.sh [run_dir] [episodes]
# Example:
#   bash scripts/eval_final.sh results/runs/balance_v2_a0p08_b0p05_g0p03 50

RUN_DIR="${1:-results/runs/balance_v2_a0p08_b0p05_g0p03}"
EPISODES="${2:-50}"
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"

MODEL_PATH="${RUN_DIR}/ppo_mrta.zip"
OUT_CSV="${RUN_DIR}/metrics_eval${EPISODES}.csv"
OUT_PNG="${RUN_DIR}/summary_eval${EPISODES}.png"

if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "Model not found: ${MODEL_PATH}"
  echo "Pass a valid run_dir as first argument."
  exit 1
fi

echo "Running final evaluation"
echo "  model:    ${MODEL_PATH}"
echo "  episodes: ${EPISODES}"
echo "  seeds:    ${SEEDS}"

python -m train.evaluate \
  --model-path "${MODEL_PATH}" \
  --episodes "${EPISODES}" \
  --seeds ${SEEDS} \
  --out-csv "${OUT_CSV}" \
  --alpha-lateness 0.08 \
  --beta-distance 0.05 \
  --gamma-congestion 0.03

python -m viz.plot_results \
  --csv "${OUT_CSV}" \
  --out "${OUT_PNG}"

echo "Done."
echo "  metrics: ${OUT_CSV}"
echo "  plot:    ${OUT_PNG}"

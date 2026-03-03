#!/usr/bin/env bash
set -euo pipefail

python -m train.train_ppo \
  --total-timesteps 20000 \
  --n-envs 2 \
  --seed 0 \
  --model-path results/ppo_mrta_quick

python -m train.evaluate \
  --model-path results/ppo_mrta_quick.zip \
  --episodes 5 \
  --seeds 0 1 2 \
  --out-csv results/metrics_quick.csv

python -m viz.plot_results \
  --csv results/metrics_quick.csv \
  --out results/summary_quick.png

echo "Quickstart finished. See results/*.csv and results/*.png"

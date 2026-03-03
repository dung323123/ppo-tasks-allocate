from __future__ import annotations

import argparse
import os
from collections import defaultdict

import pandas as pd
from stable_baselines3 import PPO

from baselines.heuristics import rollout_heuristic
from train.common import EnvConfig, make_env

METHODS = ("ppo", "na", "edf")


KEY_METRICS = [
    "throughput_per_1000",
    "mean_tardiness",
    "p95_tardiness",
    "avg_distance_per_job",
    "congestion_rate",
    "robot_utilization",
    "jobs_done",
    "sim_time",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PPO and heuristics on MRTA")
    parser.add_argument("--model-path", type=str, default="results/ppo_mrta.zip")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--methods", type=str, nargs="+", default=list(METHODS))
    parser.add_argument("--out-csv", type=str, default="results/metrics.csv")

    parser.add_argument("--grid-size", type=int, default=20)
    parser.add_argument("--n-robots", type=int, default=6)
    parser.add_argument("--top-k-jobs", type=int, default=8)
    parser.add_argument("--n-jobs-total", type=int, default=80)
    parser.add_argument("--horizon", type=float, default=1000.0)
    parser.add_argument("--max-decisions", type=int, default=5000)
    return parser.parse_args()


def eval_ppo_episode(model: PPO, env_seed: int, cfg: EnvConfig) -> dict[str, float]:
    env = make_env(seed=env_seed, cfg=cfg)
    obs, info = env.reset(seed=env_seed)
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(int(action))

    env.close()
    return {k: float(v) for k, v in info.items()}


def main() -> None:
    args = parse_args()
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)

    cfg = EnvConfig(
        grid_size=args.grid_size,
        n_robots=args.n_robots,
        top_k_jobs=args.top_k_jobs,
        n_jobs_total=args.n_jobs_total,
        horizon=args.horizon,
        max_decisions=args.max_decisions,
    )

    selected = [m.lower() for m in args.methods]
    unknown = [m for m in selected if m not in METHODS]
    if unknown:
        raise ValueError(f"Unsupported methods: {unknown}")

    model = None
    if "ppo" in selected:
        model = PPO.load(args.model_path, device="cpu")

    raw_rows: list[dict[str, float | int | str]] = []

    for method in selected:
        for seed in args.seeds:
            for ep in range(args.episodes):
                eval_seed = int(seed * 10_000 + ep)
                if method == "ppo":
                    assert model is not None
                    metrics = eval_ppo_episode(model=model, env_seed=eval_seed, cfg=cfg)
                else:
                    env = make_env(seed=eval_seed, cfg=cfg)
                    result = rollout_heuristic(env=env, policy_name=method, seed=eval_seed)
                    metrics = result.metrics
                    env.close()

                row: dict[str, float | int | str] = {
                    "method": method.upper(),
                    "seed": seed,
                    "episode": ep,
                }
                for key in KEY_METRICS:
                    row[key] = float(metrics[key])
                raw_rows.append(row)

    raw_df = pd.DataFrame(raw_rows)
    raw_path = args.out_csv.replace(".csv", "_raw.csv")
    raw_df.to_csv(raw_path, index=False)

    stats = defaultdict(dict)
    for method, grp in raw_df.groupby("method"):
        for key in KEY_METRICS:
            stats[method][f"{key}_mean"] = float(grp[key].mean())
            stats[method][f"{key}_std"] = float(grp[key].std(ddof=0))

    summary_df = pd.DataFrame.from_dict(stats, orient="index").reset_index(names=["method"])
    summary_df.to_csv(args.out_csv, index=False)

    print(f"Saved raw metrics: {raw_path}")
    print(f"Saved summary metrics: {args.out_csv}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()

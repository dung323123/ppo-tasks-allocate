from __future__ import annotations

import argparse
import importlib.util
import os

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from train.common import EnvConfig, make_env
from train.path_utils import resolve_non_overwrite_model_base


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO for MRTA environment")
    parser.add_argument("--total-timesteps", type=int, default=120_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-path", type=str, default="results/ppo_mrta")
    parser.add_argument("--log-dir", type=str, default="results/tb")
    parser.add_argument("--allow-overwrite", action="store_true")

    parser.add_argument("--grid-size", type=int, default=20)
    parser.add_argument("--n-robots", type=int, default=6)
    parser.add_argument("--top-k-jobs", type=int, default=8)
    parser.add_argument("--n-jobs-total", type=int, default=80)
    parser.add_argument("--horizon", type=float, default=1000.0)
    parser.add_argument("--max-decisions", type=int, default=5000)
    parser.add_argument("--alpha-lateness", type=float, default=0.05)
    parser.add_argument("--beta-distance", type=float, default=0.02)
    parser.add_argument("--gamma-congestion", type=float, default=0.03)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs("results", exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    cfg = EnvConfig(
        grid_size=args.grid_size,
        n_robots=args.n_robots,
        top_k_jobs=args.top_k_jobs,
        n_jobs_total=args.n_jobs_total,
        horizon=args.horizon,
        max_decisions=args.max_decisions,
        alpha_lateness=args.alpha_lateness,
        beta_distance=args.beta_distance,
        gamma_congestion=args.gamma_congestion,
    )

    def env_fn():
        return Monitor(make_env(cfg=cfg))

    vec_env = make_vec_env(env_fn, n_envs=args.n_envs, seed=args.seed)

    tensorboard_log = args.log_dir
    if importlib.util.find_spec("tensorboard") is None:
        tensorboard_log = None
        print("tensorboard is not installed; continuing without tensorboard logging.")
    enable_progress_bar = (
        importlib.util.find_spec("tqdm") is not None
        and importlib.util.find_spec("rich") is not None
    )
    if not enable_progress_bar:
        print("tqdm/rich not installed; continuing without progress bar.")

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        learning_rate=3e-4,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={"net_arch": [256, 256]},
        verbose=1,
        tensorboard_log=tensorboard_log,
        seed=args.seed,
        device="cpu",
    )

    model.learn(total_timesteps=args.total_timesteps, progress_bar=enable_progress_bar)
    resolved_model_path = resolve_non_overwrite_model_base(
        args.model_path, allow_overwrite=args.allow_overwrite
    )
    if resolved_model_path != args.model_path:
        print(f"Model path exists; saving to {resolved_model_path}.zip instead.")
    model.save(resolved_model_path)

    vec_env.close()
    print(f"Saved model to {resolved_model_path}.zip")


if __name__ == "__main__":
    main()

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from envs.mrta_env import MRTAEnv


@dataclass
class EnvConfig:
    grid_size: int = 20
    n_robots: int = 6
    top_k_jobs: int = 8
    n_jobs_total: int = 80
    horizon: float = 1000.0
    robot_speed: float = 1.0
    alpha_lateness: float = 0.02
    beta_distance: float = 0.01
    gamma_congestion: float = 0.03
    step_penalty: float = 0.001
    invalid_action_penalty: float = 0.05
    max_decisions: int = 5000


def make_env(seed: int | None = None, cfg: EnvConfig | None = None) -> MRTAEnv:
    cfg = cfg or EnvConfig()
    return MRTAEnv(
        grid_size=cfg.grid_size,
        n_robots=cfg.n_robots,
        top_k_jobs=cfg.top_k_jobs,
        n_jobs_total=cfg.n_jobs_total,
        horizon=cfg.horizon,
        robot_speed=cfg.robot_speed,
        alpha_lateness=cfg.alpha_lateness,
        beta_distance=cfg.beta_distance,
        gamma_congestion=cfg.gamma_congestion,
        step_penalty=cfg.step_penalty,
        invalid_action_penalty=cfg.invalid_action_penalty,
        max_decisions=cfg.max_decisions,
        seed=seed,
    )


def aggregate_metrics(metric_list: list[dict[str, float]]) -> dict[str, float]:
    if not metric_list:
        return {}
    keys = sorted(metric_list[0].keys())
    out: dict[str, float] = {}
    for key in keys:
        vals = np.array([m[key] for m in metric_list], dtype=np.float32)
        out[f"{key}_mean"] = float(np.mean(vals))
        out[f"{key}_std"] = float(np.std(vals))
    return out

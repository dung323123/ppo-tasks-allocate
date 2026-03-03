from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from envs.mrta_env import MRTAEnv


@dataclass
class EpisodeResult:
    episode_return: float
    metrics: dict[str, float]


def _noop_action(env: MRTAEnv) -> int:
    return env.n_robots * env.top_k_jobs


def nearest_available_action(env: MRTAEnv) -> int:
    top_jobs = env._top_k_job_ids()
    if not top_jobs:
        return _noop_action(env)

    best = None
    for rid in range(env.n_robots):
        if not env._is_robot_available(rid):
            continue
        rpos = (int(env.robots_pos[rid, 0]), int(env.robots_pos[rid, 1]))
        for slot, jid in enumerate(top_jobs):
            job = env.jobs[jid]
            d = env._dist(rpos, job.pickup)
            key = (d, slot, rid)
            if best is None or key < best[0]:
                best = (key, rid, slot)

    if best is None:
        return _noop_action(env)
    _, rid, slot = best
    return rid * env.top_k_jobs + slot


def edf_action(env: MRTAEnv) -> int:
    top_jobs = env._top_k_job_ids()
    if not top_jobs:
        return _noop_action(env)

    best = None
    for rid in range(env.n_robots):
        if not env._is_robot_available(rid):
            continue
        rpos = (int(env.robots_pos[rid, 0]), int(env.robots_pos[rid, 1]))
        for slot, jid in enumerate(top_jobs):
            job = env.jobs[jid]
            d = env._dist(rpos, job.pickup)
            key = (job.deadline, d, slot, rid)
            if best is None or key < best[0]:
                best = (key, rid, slot)

    if best is None:
        return _noop_action(env)
    _, rid, slot = best
    return rid * env.top_k_jobs + slot


def rollout_heuristic(
    env: MRTAEnv,
    policy_name: str,
    seed: int,
) -> EpisodeResult:
    if policy_name not in {"na", "edf"}:
        raise ValueError(f"Unsupported policy_name={policy_name}")

    env.reset(seed=seed)
    total_reward = 0.0
    terminated = False
    truncated = False
    info = env._last_info

    while not (terminated or truncated):
        if policy_name == "na":
            action = nearest_available_action(env)
        else:
            action = edf_action(env)
        _, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)

    return EpisodeResult(episode_return=total_reward, metrics={k: float(v) for k, v in info.items()})


__all__ = [
    "EpisodeResult",
    "nearest_available_action",
    "edf_action",
    "rollout_heuristic",
]

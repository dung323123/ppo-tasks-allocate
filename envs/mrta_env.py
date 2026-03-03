from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass
class Job:
    job_id: int
    release_time: float
    deadline: float
    priority: float
    pickup: tuple[int, int]
    dropoff: tuple[int, int]
    assigned: bool = False
    done: bool = False
    assigned_robot: int | None = None
    assigned_at: float | None = None
    completed_at: float | None = None
    travel_dist: float = 0.0


class MRTAEnv(gym.Env[np.ndarray, int]):
    """Event-driven multi-robot task allocation environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        grid_size: int = 20,
        n_robots: int = 6,
        top_k_jobs: int = 8,
        n_jobs_total: int = 80,
        horizon: float = 1000.0,
        robot_speed: float = 1.0,
        alpha_lateness: float = 0.02,
        beta_distance: float = 0.01,
        gamma_congestion: float = 0.03,
        step_penalty: float = 0.001,
        invalid_action_penalty: float = 0.05,
        max_decisions: int = 5000,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.n_robots = int(n_robots)
        self.top_k_jobs = int(top_k_jobs)
        self.n_jobs_total = int(n_jobs_total)
        self.horizon = float(horizon)
        self.robot_speed = float(robot_speed)
        self.alpha_lateness = float(alpha_lateness)
        self.beta_distance = float(beta_distance)
        self.gamma_congestion = float(gamma_congestion)
        self.step_penalty = float(step_penalty)
        self.invalid_action_penalty = float(invalid_action_penalty)
        self.max_decisions = int(max_decisions)

        self.rng = np.random.default_rng(seed)

        obs_dim = self.n_robots * 4 + self.top_k_jobs * 8 + 4
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self.n_robots * self.top_k_jobs + 1)

        self.current_time = 0.0
        self.decision_count = 0
        self.jobs: list[Job] = []
        self.robots_pos = np.zeros((self.n_robots, 2), dtype=np.int32)
        self.robots_available_at = np.zeros(self.n_robots, dtype=np.float32)
        self.robots_current_job = np.full(self.n_robots, -1, dtype=np.int32)
        self.pending_job_ids: list[int] = []
        self._last_info: dict[str, Any] = {}

    def _random_pos(self) -> tuple[int, int]:
        return (
            int(self.rng.integers(0, self.grid_size)),
            int(self.rng.integers(0, self.grid_size)),
        )

    def _dist(self, a: tuple[int, int], b: tuple[int, int]) -> float:
        return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))

    def _generate_jobs(self) -> list[Job]:
        jobs: list[Job] = []
        for job_id in range(self.n_jobs_total):
            release = float(self.rng.uniform(0.0, self.horizon * 0.8))
            pickup = self._random_pos()
            dropoff = self._random_pos()
            base_dist = self._dist(pickup, dropoff)
            slack = float(self.rng.uniform(10.0, 70.0))
            deadline = release + base_dist + slack
            priority = float(self.rng.uniform(0.5, 1.5))
            jobs.append(
                Job(
                    job_id=job_id,
                    release_time=release,
                    deadline=deadline,
                    priority=priority,
                    pickup=pickup,
                    dropoff=dropoff,
                )
            )
        jobs.sort(key=lambda j: j.release_time)
        return jobs

    def _sync_events_at_current_time(self) -> tuple[float, int, float, float]:
        reward = 0.0
        jobs_done = 0
        lateness_sum = 0.0
        distance_sum = 0.0

        # 1) Finalize every robot whose service time has finished at current_time.
        #    Completing a job yields +1 and applies lateness penalty.
        for rid in range(self.n_robots):
            jid = int(self.robots_current_job[rid])
            if jid < 0:
                continue
            if float(self.robots_available_at[rid]) <= self.current_time + 1e-8:
                job = self.jobs[jid]
                if not job.done:
                    job.done = True
                    job.completed_at = self.current_time
                    lateness = max(0.0, self.current_time - job.deadline)
                    reward += 1.0 - self.alpha_lateness * lateness
                    jobs_done += 1
                    lateness_sum += lateness
                    distance_sum += job.travel_dist
                self.robots_current_job[rid] = -1
                self.robots_pos[rid, :] = np.array(job.dropoff, dtype=np.int32)

        # 2) Refresh waiting queue with jobs that are already released.
        self.pending_job_ids = [
            j.job_id
            for j in self.jobs
            if (not j.done) and (not j.assigned) and j.release_time <= self.current_time + 1e-8
        ]

        return reward, jobs_done, lateness_sum, distance_sum

    def _next_event_time(self) -> float | None:
        # Event-driven clock: jump to the nearest job release or robot completion.
        next_release = min(
            (j.release_time for j in self.jobs if (not j.done) and (not j.assigned) and j.release_time > self.current_time + 1e-8),
            default=None,
        )
        next_robot_free = min(
            (float(self.robots_available_at[i]) for i in range(self.n_robots) if self.robots_current_job[i] >= 0 and float(self.robots_available_at[i]) > self.current_time + 1e-8),
            default=None,
        )

        if next_release is None:
            return next_robot_free
        if next_robot_free is None:
            return next_release
        return min(next_release, next_robot_free)

    def _congestion_proxy(self, candidate_pickup: tuple[int, int] | None = None) -> float:
        # Simple density proxy: fraction of robot-job pickup pairs within a short radius.
        # This is intentionally lightweight (no physical collision simulation).
        points: list[tuple[int, int]] = []
        for rid in range(self.n_robots):
            jid = int(self.robots_current_job[rid])
            if jid >= 0:
                points.append(self.jobs[jid].pickup)
        if candidate_pickup is not None:
            points.append(candidate_pickup)
        if len(points) <= 1:
            return 0.0

        crowded = 0
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                if self._dist(points[i], points[j]) <= 3.0:
                    crowded += 1
        max_pairs = len(points) * (len(points) - 1) / 2
        return float(crowded / max_pairs) if max_pairs > 0 else 0.0

    def _is_robot_available(self, rid: int) -> bool:
        return float(self.robots_available_at[rid]) <= self.current_time + 1e-8 and int(self.robots_current_job[rid]) < 0

    def _rank_jobs(self) -> list[int]:
        # Smaller slack is more urgent; then prefer longer-waiting and higher-priority jobs.
        available = []
        for jid in self.pending_job_ids:
            job = self.jobs[jid]
            wait = self.current_time - job.release_time
            slack = job.deadline - self.current_time
            available.append((slack, -wait, -job.priority, jid))
        available.sort(key=lambda x: (x[0], x[1], x[2]))
        return [x[3] for x in available]

    def _top_k_job_ids(self) -> list[int]:
        ranked = self._rank_jobs()
        return ranked[: self.top_k_jobs]

    def _decode_action(self, action: int) -> tuple[int | None, int | None]:
        # Flat action index -> (robot_id, ranked_job_slot), with the last action as NO-OP.
        noop = self.n_robots * self.top_k_jobs
        if action == noop:
            return None, None
        rid = action // self.top_k_jobs
        slot = action % self.top_k_jobs
        return int(rid), int(slot)

    def _all_done(self) -> bool:
        return all(j.done for j in self.jobs)

    def _compute_utilization(self) -> float:
        if self.current_time <= 1e-8:
            return 0.0
        busy_time = 0.0
        for j in self.jobs:
            if j.done and j.assigned_at is not None and j.completed_at is not None:
                busy_time += j.completed_at - j.assigned_at
        denom = self.n_robots * self.current_time
        return float(100.0 * busy_time / denom) if denom > 0 else 0.0

    def _gather_metrics(self) -> dict[str, float]:
        done_jobs = [j for j in self.jobs if j.done]
        n_done = len(done_jobs)
        if n_done == 0:
            return {
                "jobs_done": 0.0,
                "throughput_per_1000": 0.0,
                "mean_tardiness": 0.0,
                "p95_tardiness": 0.0,
                "avg_distance_per_job": 0.0,
                "congestion_rate": 0.0,
                "robot_utilization": self._compute_utilization(),
                "sim_time": self.current_time,
            }

        tardiness = np.array([max(0.0, float(j.completed_at) - j.deadline) for j in done_jobs], dtype=np.float32)
        distances = np.array([j.travel_dist for j in done_jobs], dtype=np.float32)
        throughput = float(1000.0 * n_done / max(1e-6, self.current_time))
        return {
            "jobs_done": float(n_done),
            "throughput_per_1000": throughput,
            "mean_tardiness": float(np.mean(tardiness)),
            "p95_tardiness": float(np.percentile(tardiness, 95)),
            "avg_distance_per_job": float(np.mean(distances)),
            "congestion_rate": float(self._congestion_proxy(None)),
            "robot_utilization": self._compute_utilization(),
            "sim_time": self.current_time,
        }

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(self.observation_space.shape[0], dtype=np.float32)
        idx = 0

        g = max(1.0, self.grid_size - 1)
        h = max(1.0, self.horizon)

        # Robot block: [x, y, time_to_available, busy_flag] per robot.
        for rid in range(self.n_robots):
            x, y = self.robots_pos[rid]
            avail_in = max(0.0, float(self.robots_available_at[rid]) - self.current_time)
            busy = 1.0 if self.robots_current_job[rid] >= 0 else 0.0
            obs[idx : idx + 4] = np.array(
                [
                    2.0 * (x / g) - 1.0,
                    2.0 * (y / g) - 1.0,
                    2.0 * (avail_in / h) - 1.0,
                    2.0 * busy - 1.0,
                ],
                dtype=np.float32,
            )
            idx += 4

        top_jobs = self._top_k_job_ids()
        # Job block: top-K waiting jobs sorted by urgency (slack/priority/waiting).
        for slot in range(self.top_k_jobs):
            if slot >= len(top_jobs):
                idx += 8
                continue
            job = self.jobs[top_jobs[slot]]
            waiting = max(0.0, self.current_time - job.release_time)
            slack = job.deadline - self.current_time
            released = 1.0 if job.release_time <= self.current_time + 1e-8 else 0.0
            obs[idx : idx + 8] = np.array(
                [
                    2.0 * (job.pickup[0] / g) - 1.0,
                    2.0 * (job.pickup[1] / g) - 1.0,
                    2.0 * (job.dropoff[0] / g) - 1.0,
                    2.0 * (job.dropoff[1] / g) - 1.0,
                    np.tanh(waiting / 30.0),
                    np.tanh(slack / 30.0),
                    np.tanh(job.priority),
                    2.0 * released - 1.0,
                ],
                dtype=np.float32,
            )
            idx += 8

        busy_ratio = float(np.mean(self.robots_current_job >= 0))
        waiting_ratio = float(len(self.pending_job_ids) / max(1, self.n_jobs_total))
        # Global block: simulation time, busy ratio, waiting ratio, congestion proxy.
        obs[idx : idx + 4] = np.array(
            [
                2.0 * (self.current_time / h) - 1.0,
                2.0 * busy_ratio - 1.0,
                2.0 * waiting_ratio - 1.0,
                2.0 * self._congestion_proxy(None) - 1.0,
            ],
            dtype=np.float32,
        )

        return obs

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.current_time = 0.0
        self.decision_count = 0
        self.jobs = self._generate_jobs()

        self.robots_pos = np.array([self._random_pos() for _ in range(self.n_robots)], dtype=np.int32)
        self.robots_available_at = np.zeros(self.n_robots, dtype=np.float32)
        self.robots_current_job = np.full(self.n_robots, -1, dtype=np.int32)

        self._sync_events_at_current_time()
        obs = self._get_obs()
        info = self._gather_metrics()
        self._last_info = info
        return obs, info

    def step(self, action: int):
        self.decision_count += 1
        # Small per-step penalty discourages excessive NO-OP behavior.
        reward = -self.step_penalty

        # Apply all pending events at current_time before interpreting the new decision.
        done_r, done_jobs, late_sum, dist_sum = self._sync_events_at_current_time()
        reward += done_r

        rid, slot = self._decode_action(int(action))
        assigned = False

        if rid is None:
            pass
        else:
            top_jobs = self._top_k_job_ids()
            if (
                rid < 0
                or rid >= self.n_robots
                or slot < 0
                or slot >= len(top_jobs)
                or not self._is_robot_available(rid)
            ):
                reward -= self.invalid_action_penalty
            else:
                jid = top_jobs[slot]
                job = self.jobs[jid]
                if job.assigned or job.done:
                    reward -= self.invalid_action_penalty
                else:
                    # Assignment cost model:
                    # robot -> pickup + pickup -> dropoff, then robot stays busy for that duration.
                    robot_pos = (int(self.robots_pos[rid, 0]), int(self.robots_pos[rid, 1]))
                    d1 = self._dist(robot_pos, job.pickup)
                    d2 = self._dist(job.pickup, job.dropoff)
                    travel = (d1 + d2) / max(1e-6, self.robot_speed)
                    congestion = self._congestion_proxy(job.pickup)

                    job.assigned = True
                    job.assigned_robot = rid
                    job.assigned_at = self.current_time
                    job.travel_dist = d1 + d2

                    self.robots_current_job[rid] = jid
                    self.robots_available_at[rid] = self.current_time + travel

                    # Immediate shaping terms for assignment quality.
                    reward -= self.beta_distance * (d1 + d2)
                    reward -= self.gamma_congestion * congestion
                    assigned = True

        # If no assignment was made, advance time to the next event to avoid idle micro-steps.
        if not assigned:
            nxt = self._next_event_time()
            if nxt is not None:
                self.current_time = min(float(nxt), self.horizon)
                add_r, add_done, add_late, add_dist = self._sync_events_at_current_time()
                reward += add_r
                done_jobs += add_done
                late_sum += add_late
                dist_sum += add_dist
            else:
                self.current_time = self.horizon

        terminated = False
        truncated = False

        if self._all_done():
            terminated = True
        elif self.current_time >= self.horizon and np.all(self.robots_current_job < 0):
            # Stop only when horizon is reached and no robot is still executing a job.
            terminated = True

        if self.decision_count >= self.max_decisions:
            truncated = True

        # Return both episode-level KPIs and per-step debug counters.
        info = self._gather_metrics()
        info.update(
            {
                "step_jobs_done": float(done_jobs),
                "step_lateness": float(late_sum),
                "step_distance": float(dist_sum),
                "decision_count": float(self.decision_count),
            }
        )
        self._last_info = info

        obs = self._get_obs()
        return obs, float(reward), terminated, truncated, info


__all__ = ["MRTAEnv"]

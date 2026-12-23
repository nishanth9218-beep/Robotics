"""Multiprocessing vectorized MuJoCo environment for fast parallel RL rollouts."""
from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from .env import QuadrupedEnv


def _worker(
    conn: Connection,
    world: str,
    decimation: int,
    episode_seconds: float,
    seed: int,
    curriculum_level: float,
    include_history: bool,
) -> None:
    env = QuadrupedEnv(
        world=world,
        decimation=decimation,
        episode_seconds=episode_seconds,
        seed=seed,
        curriculum_level=curriculum_level,
        include_history=include_history,
    )
    while True:
        cmd, payload = conn.recv()
        if cmd == "reset":
            obs = env.reset()
            conn.send(obs)
        elif cmd == "step":
            obs, rew, done, info = env.step(payload)
            if done:
                info["terminal_x"] = info["x_pos"]
                obs = env.reset()
            conn.send((obs, rew, done, info))
        elif cmd == "set_curriculum":
            env.curriculum_level = float(payload)
            conn.send(True)
        elif cmd == "close":
            conn.close()
            break


class SubprocVecEnv:
    def __init__(
        self,
        num_envs: int = 8,
        world: str = "mixed",
        decimation: int = 5,
        episode_seconds: float = 10.0,
        seed: int = 0,
        curriculum_level: float = 0.3,
        include_history: bool = True,
    ) -> None:
        self.num_envs = num_envs
        ctx = mp.get_context("spawn")
        self.parent_conns: list[Connection] = []
        self.procs: list[mp.Process] = []
        for i in range(num_envs):
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker,
                args=(
                    c_conn,
                    world,
                    decimation,
                    episode_seconds,
                    seed + i * 17,
                    curriculum_level,
                    include_history,
                ),
                daemon=True,
            )
            proc.start()
            c_conn.close()
            self.parent_conns.append(p_conn)
            self.procs.append(proc)

    def reset(self) -> dict[str, np.ndarray]:
        for c in self.parent_conns:
            c.send(("reset", None))
        obs_list = [c.recv() for c in self.parent_conns]
        return self._stack_obs(obs_list)

    def step(
        self, actions: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, list[dict[str, Any]]]:
        for c, a in zip(self.parent_conns, actions):
            c.send(("step", a))
        results = [c.recv() for c in self.parent_conns]
        obs_list, rews, dones, infos = zip(*results)
        return (
            self._stack_obs(list(obs_list)),
            np.asarray(rews, dtype=np.float32),
            np.asarray(dones, dtype=bool),
            list(infos),
        )

    def set_curriculum(self, level: float) -> None:
        for c in self.parent_conns:
            c.send(("set_curriculum", level))
        for c in self.parent_conns:
            c.recv()

    @staticmethod
    def _stack_obs(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        keys = obs_list[0].keys()
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in keys}

    def close(self) -> None:
        for c in self.parent_conns:
            try:
                c.send(("close", None))
            except BrokenPipeError:
                pass
        for p in self.procs:
            p.join(timeout=2.0)

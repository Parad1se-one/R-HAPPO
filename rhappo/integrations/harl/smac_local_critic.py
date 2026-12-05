"""SMAC local-critic helpers for IPPO-style HARL baselines."""

from __future__ import annotations

from contextlib import contextmanager
import copy
from typing import Iterator

import numpy as np

from rhappo.integrations.harl.bootstrap import ensure_harl_on_path


def _local_share_obs(obs: np.ndarray) -> np.ndarray:
    return np.asarray(obs, dtype=np.float32).copy()


class SMACLocalCriticWrapper:
    """Expose local observations as critic inputs while preserving SMAC behavior."""

    def __init__(self, env) -> None:
        self._env = env
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        self.share_observation_space = list(env.observation_space)

    def reset(self):
        obs, _share_obs, available_actions = self._env.reset()
        return obs, _local_share_obs(obs), available_actions

    def step(self, actions):
        obs, _share_obs, rewards, dones, infos, available_actions = self._env.step(actions)
        return obs, _local_share_obs(obs), rewards, dones, infos, available_actions

    def __getattr__(self, name: str):
        return getattr(self._env, name)


def _make_smac_env_factory(*, seed: int, rank: int, env_args: dict, eval_mode: bool):
    ensure_harl_on_path()
    from harl.envs.smac.StarCraft2_Env import StarCraft2Env

    def init_env():
        env = SMACLocalCriticWrapper(StarCraft2Env(env_args))
        if eval_mode:
            env.seed(seed * 50000 + rank * 10000)
        else:
            env.seed(seed + rank * 1000)
        return env

    return init_env


def _make_smac_local_critic_envs(
    *,
    seed: int,
    n_threads: int,
    env_args: dict,
    eval_mode: bool,
):
    ensure_harl_on_path()
    from harl.envs.env_wrappers import ShareDummyVecEnv, ShareSubprocVecEnv

    env_fns = [
        _make_smac_env_factory(
            seed=seed,
            rank=rank,
            env_args=copy.deepcopy(env_args),
            eval_mode=eval_mode,
        )
        for rank in range(int(n_threads))
    ]
    if int(n_threads) == 1:
        return ShareDummyVecEnv([env_fns[0]])
    return ShareSubprocVecEnv(env_fns)


@contextmanager
def patch_smac_local_critic_factories(enabled: bool) -> Iterator[None]:
    """Patch HARL env factories so SMAC uses local observations for the critic."""

    if not enabled:
        yield
        return

    ensure_harl_on_path()
    import harl.runners.on_policy_base_runner as base_runner

    original_make_train_env = base_runner.make_train_env
    original_make_eval_env = base_runner.make_eval_env

    def patched_make_train_env(env_name, seed, n_threads, env_args):
        if env_name == "smac" and env_args.get("use_local_critic_share_obs"):
            return _make_smac_local_critic_envs(
                seed=int(seed),
                n_threads=int(n_threads),
                env_args=env_args,
                eval_mode=False,
            )
        return original_make_train_env(env_name, seed, n_threads, env_args)

    def patched_make_eval_env(env_name, seed, n_threads, env_args):
        if env_name == "smac" and env_args.get("use_local_critic_share_obs"):
            return _make_smac_local_critic_envs(
                seed=int(seed),
                n_threads=int(n_threads),
                env_args=env_args,
                eval_mode=True,
            )
        return original_make_eval_env(env_name, seed, n_threads, env_args)

    base_runner.make_train_env = patched_make_train_env
    base_runner.make_eval_env = patched_make_eval_env
    try:
        yield
    finally:
        base_runner.make_train_env = original_make_train_env
        base_runner.make_eval_env = original_make_eval_env


class IPPOHARunner:
    """MAPPO runner variant whose critic only sees local observations."""

    def __init__(self, args, algo_args, env_args):
        ensure_harl_on_path()
        from harl.runners.on_policy_ma_runner import OnPolicyMARunner

        self.args = args
        self.algo_args = algo_args
        self.env_args = copy.deepcopy(env_args)
        self.env_args["use_local_critic_share_obs"] = True
        with patch_smac_local_critic_factories(True):
            self._runner = OnPolicyMARunner(self.args, self.algo_args, self.env_args)

    def __getattr__(self, name: str):
        return getattr(self._runner, name)


"""HARL vector-environment adapter for the rooted-forest toy."""

from __future__ import annotations

from contextlib import contextmanager

from rhappo.envs.rooted_forest_toy import RootedForestToyEnv
from rhappo.integrations.harl.bootstrap import ensure_harl_on_path
from rhappo.integrations.harl.rhappo_runner import RHAPPOHARunner

ensure_harl_on_path()

from harl.envs.env_wrappers import ShareDummyVecEnv, ShareSubprocVecEnv


def make_rooted_forest_vec_env(
    seed: int,
    n_threads: int,
    env_args: dict[str, object],
    *,
    eval_mode: bool,
):
    """Create seeded HARL vector environments without modifying HARL itself."""

    def get_env_fn(rank: int):
        def init_env():
            env = RootedForestToyEnv(env_args)
            rank_seed = (
                int(seed) * 50_000 + rank * 10_000
                if eval_mode
                else int(seed) + rank * 1_000
            )
            env.seed(rank_seed)
            return env

        return init_env

    env_fns = [get_env_fn(rank) for rank in range(int(n_threads))]
    if int(n_threads) == 1:
        return ShareDummyVecEnv(env_fns)
    return ShareSubprocVecEnv(env_fns)


@contextmanager
def _patched_harl_env_factory():
    from harl.runners import on_policy_base_runner

    original_train = on_policy_base_runner.make_train_env
    original_eval = on_policy_base_runner.make_eval_env

    def make_train_env(env_name, seed, n_threads, env_args):
        if env_args.get("rhappo_rooted_forest"):
            return make_rooted_forest_vec_env(
                seed, n_threads, env_args, eval_mode=False
            )
        return original_train(env_name, seed, n_threads, env_args)

    def make_eval_env(env_name, seed, n_threads, env_args):
        if env_args.get("rhappo_rooted_forest"):
            return make_rooted_forest_vec_env(seed, n_threads, env_args, eval_mode=True)
        return original_eval(env_name, seed, n_threads, env_args)

    on_policy_base_runner.make_train_env = make_train_env
    on_policy_base_runner.make_eval_env = make_eval_env
    try:
        yield
    finally:
        on_policy_base_runner.make_train_env = original_train
        on_policy_base_runner.make_eval_env = original_eval


class RootedForestToyHARunner(RHAPPOHARunner):
    """R-HAPPO runner using the local rooted-forest environment adapter."""

    def __init__(self, args, algo_args, env_args, **kwargs):
        with _patched_harl_env_factory():
            super().__init__(args, algo_args, env_args, **kwargs)

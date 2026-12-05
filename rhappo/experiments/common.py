"""Shared helpers for R-HAPPO experiment entry points."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from typing import Sequence

from rhappo.envs.ma_mujoco import MAMuJoCoTaskSpec
from rhappo.integrations.harl.bootstrap import ensure_harl_on_path, results_root


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    title: str
    objective: str
    environment: str
    scenarios: tuple[str, ...]
    baselines: tuple[str, ...]
    metrics: tuple[str, ...]
    seeds: int
    stop_timesteps: int
    notes: tuple[str, ...] = ()


def _episode_interval_from_steps(
    requested_steps: int, episode_length: int, n_rollout_threads: int
) -> int:
    per_update = episode_length * n_rollout_threads
    return max(1, requested_steps // per_update)


def _configure_harl_defaults(
    *,
    algo_name: str,
    task_spec: MAMuJoCoTaskSpec,
    seed: int,
    total_env_steps: int,
    log_interval: int,
    n_rollout_threads: int,
    use_eval: bool,
    cuda: bool,
    update_order: str,
) -> tuple[dict, dict, dict]:
    ensure_harl_on_path()
    from harl.utils.configs_tools import get_defaults_yaml_args

    algo_args, env_args = get_defaults_yaml_args("happo", "mamujoco")
    env_args.update(task_spec.to_env_args())
    algo_args["seed"]["seed"] = int(seed)
    algo_args["device"]["cuda"] = bool(cuda)
    algo_args["train"]["n_rollout_threads"] = int(n_rollout_threads)
    algo_args["train"]["num_env_steps"] = int(total_env_steps)
    algo_args["train"]["log_interval"] = _episode_interval_from_steps(
        int(log_interval),
        int(algo_args["train"]["episode_length"]),
        int(n_rollout_threads),
    )
    algo_args["train"]["eval_interval"] = max(
        algo_args["train"]["log_interval"],
        algo_args["train"]["eval_interval"],
    )
    if update_order not in {"fixed", "shuffle"}:
        raise ValueError(f"unsupported update_order={update_order!r}")
    algo_args["algo"]["fixed_order"] = update_order == "fixed"
    algo_args["eval"]["use_eval"] = bool(use_eval)
    algo_args["logger"]["log_dir"] = str(results_root())
    main_args = {
        "algo": algo_name,
        "env": "mamujoco",
        "exp_name": f"{algo_name}_{task_spec.task}_{task_spec.partition}",
        "load_config": "",
    }
    return main_args, algo_args, env_args


def run_mamujoco_experiment(
    *,
    algo_name: str,
    task_spec: MAMuJoCoTaskSpec,
    seed: int,
    total_env_steps: int,
    log_interval: int,
    n_rollout_threads: int = 1,
    use_eval: bool = False,
    cuda: bool = False,
    exp_name: str | None = None,
    update_order: str = "fixed",
    variance_output_path: Path | None = None,
    allow_non_forest: bool = False,
    factor_strategy: str | None = None,
) -> Path:
    main_args, algo_args, env_args = _configure_harl_defaults(
        algo_name=algo_name,
        task_spec=task_spec,
        seed=seed,
        total_env_steps=total_env_steps,
        log_interval=log_interval,
        n_rollout_threads=n_rollout_threads,
        use_eval=use_eval,
        cuda=cuda,
        update_order=update_order,
    )
    if exp_name is not None:
        main_args["exp_name"] = exp_name

    from rhappo.integrations.harl.mamujoco_compat import (
        install_mamujoco_compat,
    )

    install_mamujoco_compat()

    if algo_name == "happo":
        from harl.runners import RUNNER_REGISTRY
        runner = RUNNER_REGISTRY["happo"](main_args, algo_args, env_args)
    elif algo_name == "rhappo":
        from rhappo.integrations.harl.rhappo_runner import RHAPPOHARunner

        runner = RHAPPOHARunner(
            main_args,
            algo_args,
            env_args,
            dag_path=task_spec.dag_path,
            variance_log_interval=log_interval,
            variance_output_path=variance_output_path,
            allow_non_forest=allow_non_forest,
            factor_strategy=factor_strategy,
        )
    else:
        raise ValueError(f"unsupported algo_name={algo_name!r}")

    try:
        runner.run()
        return Path(runner.run_dir)
    finally:
        runner.close()


def run_algorithm_suite(
    *,
    algo: str,
    task_specs: Sequence[MAMuJoCoTaskSpec],
    seed: int,
    total_env_steps: int,
    log_interval: int,
    n_rollout_threads: int = 1,
    use_eval: bool = False,
    cuda: bool = False,
    exp_prefix: str,
    update_order: str = "fixed",
) -> dict[str, list[str]]:
    algos = [algo] if algo != "both" else ["happo", "rhappo"]
    outputs: dict[str, list[str]] = {algo_name: [] for algo_name in algos}
    for algo_name in algos:
        for task_spec in task_specs:
            run_dir = run_mamujoco_experiment(
                algo_name=algo_name,
                task_spec=task_spec,
                seed=seed,
                total_env_steps=total_env_steps,
                log_interval=log_interval,
                n_rollout_threads=n_rollout_threads,
                use_eval=use_eval,
                cuda=cuda,
                exp_name=f"{exp_prefix}_{algo_name}_{task_spec.task}_{task_spec.partition}_seed{seed}",
                update_order=update_order,
            )
            outputs[algo_name].append(str(run_dir))
    return outputs


def write_summary(path: Path, payload: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path

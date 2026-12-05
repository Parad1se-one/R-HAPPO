"""SMAC HAPPO-family experiment entry point."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from rhappo.envs.smac import (
    SMACTaskSpec,
    available_smac_tasks,
    available_smac_partitions,
    collect_smac_precheck,
    default_smac_partition,
    get_smac_task,
    precheck_smac_task,
    write_smac_analysis_manifest,
)
from rhappo.integrations.harl.bootstrap import ensure_harl_on_path, results_root


def _episode_interval_from_steps(
    requested_steps: int, episode_length: int, n_rollout_threads: int
) -> int:
    per_update = episode_length * n_rollout_threads
    return max(1, requested_steps // per_update)


def write_summary(path: Path, payload: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


CLASSIC_UPDATE_ORDERS = ("shuffle", "fixed")
HAPPO_UPDATE_ORDERS = (*CLASSIC_UPDATE_ORDERS, "random_all", "random_topo")
RHAPPO_UPDATE_ORDERS = (
    "shuffle",
    "fixed",
    "random_topo",
    "full_shuffle",
    "priority_desc",
    "priority_desc_soft",
)
A2PO_UPDATE_ORDERS = ("shuffle", "fixed", "semi_greedy", "greedy")


def _allowed_update_orders_for_algo(algo_name: str) -> tuple[str, ...]:
    if algo_name == "happo":
        return HAPPO_UPDATE_ORDERS
    if algo_name in {"clip_happo", "r_clip_happo"}:
        return CLASSIC_UPDATE_ORDERS
    if algo_name == "rhappo":
        return RHAPPO_UPDATE_ORDERS
    if algo_name in {"a2po", "r_a2po"}:
        return A2PO_UPDATE_ORDERS
    raise ValueError(f"unsupported algo_name={algo_name!r}")


def _resolve_update_orders(algo_name: str, update_order: str) -> list[str]:
    allowed = _allowed_update_orders_for_algo(algo_name)
    if update_order == "auto":
        if algo_name in {"a2po", "r_a2po"}:
            return ["semi_greedy"]
        return list(CLASSIC_UPDATE_ORDERS)
    if update_order == "both":
        return list(allowed)
    if update_order not in allowed:
        raise ValueError(
            f"unsupported update_order={update_order!r} for algo_name={algo_name!r}"
        )
    return [update_order]


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_smac_tuned_config(task_spec: SMACTaskSpec) -> tuple[dict, dict, dict]:
    payload = _read_json(task_spec.tuned_config_path())
    return (
        copy.deepcopy(payload["main_args"]),
        copy.deepcopy(payload["algo_args"]),
        copy.deepcopy(payload["env_args"]),
    )


def configure_smac_harl_args(
    *,
    algo_name: str,
    task_spec: SMACTaskSpec,
    seed: int,
    total_env_steps: int,
    log_interval: int,
    n_rollout_threads: int,
    use_eval: bool,
    cuda: bool,
    update_order: str,
    exp_name: str,
    model_dir: str | None = None,
) -> tuple[dict, dict, dict]:
    if algo_name not in {
        "happo",
        "rhappo",
        "clip_happo",
        "r_clip_happo",
        "a2po",
        "r_a2po",
    }:
        raise ValueError(f"unsupported algo_name={algo_name!r}")
    if update_order not in _allowed_update_orders_for_algo(algo_name):
        raise ValueError(
            f"unsupported update_order={update_order!r} for algo_name={algo_name!r}"
        )

    main_args, algo_args, env_args = load_smac_tuned_config(task_spec)
    env_args.update(task_spec.to_env_args())
    main_args.update(
        {
            "algo": algo_name,
            "env": "smac",
            "exp_name": exp_name,
            "load_config": "",
        }
    )
    algo_args["seed"]["seed"] = int(seed)
    algo_args["device"]["cuda"] = bool(cuda)
    algo_args["train"]["n_rollout_threads"] = int(n_rollout_threads)
    algo_args["train"]["num_env_steps"] = int(total_env_steps)
    algo_args["train"]["log_interval"] = _episode_interval_from_steps(
        int(log_interval),
        int(algo_args["train"]["episode_length"]),
        int(n_rollout_threads),
    )
    algo_args["train"]["eval_interval"] = max(1, algo_args["train"]["log_interval"])
    algo_args["train"]["model_dir"] = model_dir
    algo_args["eval"]["use_eval"] = bool(use_eval)
    algo_args["algo"]["fixed_order"] = update_order == "fixed"
    if algo_name == "rhappo" or (
        algo_name == "happo" and update_order in {"random_all", "random_topo"}
    ):
        algo_args["algo"]["rhappo_order_strategy"] = update_order
        algo_args["algo"]["rhappo_factor_strategy"] = (
            "predecessor" if algo_name == "happo" else "ancestor"
        )
        algo_args["algo"]["rhappo_order_seed"] = int(seed) + 1_000_003
        if update_order == "priority_desc_soft":
            algo_args["algo"]["rhappo_priority_temperature"] = 1.0
            algo_args["algo"]["rhappo_priority_uniform_mix"] = 0.15
    if algo_name in {"a2po", "r_a2po"}:
        algo_args["algo"]["other_clip_param"] = 0.1
        algo_args["algo"]["a2po_order_strategy"] = update_order
    algo_args["logger"]["log_dir"] = str(results_root())
    return main_args, algo_args, env_args


def _variant_key(algo_name: str, update_order: str) -> str:
    return f"{algo_name}_{update_order}"


def _run_smac_experiment(
    *,
    algo_name: str,
    task_spec: SMACTaskSpec,
    seed: int,
    total_env_steps: int,
    log_interval: int,
    n_rollout_threads: int,
    use_eval: bool,
    cuda: bool,
    update_order: str,
    exp_name: str,
    results_subdir: str,
    variance_output_path: Path | None = None,
    model_dir: str | None = None,
    official_faithful: bool = True,
) -> Path:
    ensure_harl_on_path()
    if algo_name in {"a2po", "r_a2po"}:
        from rhappo.integrations.a2po_official.smac_runner import (
            run_official_a2po_smac,
        )

        run_dir, _ = run_official_a2po_smac(
            algo_name=algo_name,
            task_spec=task_spec,
            seed=seed,
            total_env_steps=total_env_steps,
            log_interval=log_interval,
            n_rollout_threads=n_rollout_threads,
            use_eval=use_eval,
            cuda=cuda,
            update_order=update_order,
            exp_name=exp_name,
            results_subdir=results_subdir,
            model_dir=model_dir,
            variance_output_path=(
                str(variance_output_path) if variance_output_path is not None else None
            ),
            variance_log_interval=log_interval,
            official_faithful=official_faithful,
        )
        return run_dir

    main_args, algo_args, env_args = configure_smac_harl_args(
        algo_name=algo_name,
        task_spec=task_spec,
        seed=seed,
        total_env_steps=total_env_steps,
        log_interval=log_interval,
        n_rollout_threads=n_rollout_threads,
        use_eval=use_eval,
        cuda=cuda,
        update_order=update_order,
        exp_name=exp_name,
        model_dir=model_dir,
    )

    if algo_name == "happo" and update_order in {"random_all", "random_topo"}:
        from rhappo.integrations.harl.rhappo_runner import RHAPPOHARunner

        runner = RHAPPOHARunner(
            main_args,
            algo_args,
            env_args,
            dag_path=task_spec.dag_path,
            variance_log_interval=log_interval,
            variance_output_path=variance_output_path,
            factor_strategy="predecessor",
        )
    elif algo_name == "happo":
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
        )
    elif algo_name == "clip_happo":
        from rhappo.integrations.harl.clip_happo_runner import ClipHAPPOHARunner

        runner = ClipHAPPOHARunner(main_args, algo_args, env_args)
    elif algo_name == "r_clip_happo":
        from rhappo.integrations.harl.r_clip_happo_runner import RClipHAPPOHARunner

        runner = RClipHAPPOHARunner(
            main_args,
            algo_args,
            env_args,
            dag_path=task_spec.dag_path,
            variance_log_interval=log_interval,
            variance_output_path=variance_output_path,
        )
    else:
        raise ValueError(f"Unsupported optimizer: {algo_name}")

    try:
        runner.run()
        return Path(runner.run_dir)
    finally:
        runner.close()

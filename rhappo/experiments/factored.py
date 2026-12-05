"""Learned factored HAPPO/R-HAPPO experiment entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rhappo.integrations.harl.bootstrap import (
    ensure_harl_on_path,
    repo_root,
    results_root,
)


TOY_TASKS = {
    "tree7": {
        "scenario": "RF-Tree-7",
        "partition": "balanced_binary_tree",
        "dag_path": repo_root()
        / "rhappo"
        / "configs"
        / "dags"
        / "toy_rf_tree7.yaml",
    },
    "forest2x7": {
        "scenario": "RF-Forest-2x7",
        "partition": "two_balanced_binary_trees",
        "dag_path": repo_root()
        / "rhappo"
        / "configs"
        / "dags"
        / "toy_rf_forest2x7.yaml",
    },
}


def _episode_interval(requested_steps: int, episode_length: int, n_threads: int) -> int:
    return max(1, int(requested_steps) // (int(episode_length) * int(n_threads)))


def configure_toy_args(
    *,
    method: str,
    graph_type: str = "tree7",
    seed: int,
    total_env_steps: int,
    log_interval: int,
    n_rollout_threads: int,
    cuda: bool,
    exp_name: str,
) -> tuple[dict, dict, dict]:
    if method not in {"happo", "rhappo"}:
        raise ValueError(f"unsupported method={method!r}")
    if graph_type not in TOY_TASKS:
        raise ValueError(f"unsupported graph_type={graph_type!r}")
    task = TOY_TASKS[graph_type]

    ensure_harl_on_path()
    from harl.utils.configs_tools import get_defaults_yaml_args

    algo_args, env_args = get_defaults_yaml_args("happo", "gym")
    main_args = {
        "algo": method,
        "env": "gym",
        "exp_name": exp_name,
        "load_config": "",
    }
    env_args.update(
        {
            "scenario": task["scenario"],
            "rhappo_rooted_forest": True,
            "rhappo_partition": task["partition"],
            "graph_type": graph_type,
            "horizon": 4,
            "noise_eta": 0.03,
            "state_type": "EP",
        }
    )

    episode_length = 100
    algo_args["seed"].update({"seed_specify": True, "seed": int(seed)})
    algo_args["device"].update(
        {"cuda": bool(cuda), "cuda_deterministic": True, "torch_threads": 2}
    )
    algo_args["train"].update(
        {
            "n_rollout_threads": int(n_rollout_threads),
            "num_env_steps": int(total_env_steps),
            "episode_length": episode_length,
            "log_interval": _episode_interval(
                log_interval, episode_length, n_rollout_threads
            ),
            "eval_interval": _episode_interval(
                log_interval, episode_length, n_rollout_threads
            ),
            "use_valuenorm": True,
            "use_linear_lr_decay": False,
            "use_proper_time_limits": True,
            "model_dir": None,
        }
    )
    algo_args["eval"].update(
        {"use_eval": True, "n_eval_rollout_threads": 20, "eval_episodes": 100}
    )
    algo_args["model"].update(
        {
            "hidden_sizes": [32, 32],
            "activation_func": "tanh",
            "lr": 3e-4,
            "critic_lr": 3e-4,
            "use_recurrent_policy": False,
            "use_naive_recurrent_policy": False,
        }
    )
    algo_args["algo"].update(
        {
            "ppo_epoch": 5,
            "critic_epoch": 5,
            "actor_num_mini_batch": 4,
            "critic_num_mini_batch": 4,
            "clip_param": 0.2,
            "entropy_coef": 0.01,
            "value_loss_coef": 0.5,
            "max_grad_norm": 10.0,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "share_param": False,
            "fixed_order": False,
            "rhappo_order_strategy": "random_topo",
            "rhappo_factor_strategy": (
                "predecessor" if method == "happo" else "ancestor"
            ),
            "rhappo_order_seed": int(seed) + 1_000_003,
        }
    )
    algo_args["logger"]["log_dir"] = str(results_root())
    return main_args, algo_args, env_args


def run_toy_experiment(
    *,
    method: str,
    graph_type: str,
    seed: int,
    total_env_steps: int,
    log_interval: int,
    n_rollout_threads: int,
    cuda: bool,
    results_subdir: str,
) -> dict[str, object]:
    task = TOY_TASKS[graph_type]
    exp_name = f"aaai2027_toy_{graph_type}_{method}_random_topo_seed{seed}"
    main_args, algo_args, env_args = configure_toy_args(
        method=method,
        graph_type=graph_type,
        seed=seed,
        total_env_steps=total_env_steps,
        log_interval=log_interval,
        n_rollout_threads=n_rollout_threads,
        cuda=cuda,
        exp_name=exp_name,
    )
    output_root = results_root() / results_subdir
    variance_path = output_root / f"diagnostics_{method}_random_topo_seed{seed}.csv"

    from rhappo.integrations.harl.rooted_forest_toy import (
        RootedForestToyHARunner,
    )

    runner = RootedForestToyHARunner(
        main_args,
        algo_args,
        env_args,
        dag_path=task["dag_path"],
        variance_log_interval=log_interval,
        variance_output_path=variance_path,
        factor_strategy="predecessor" if method == "happo" else "ancestor",
    )
    try:
        runner.run()
        payload = {
            "method": method,
            "graph_type": graph_type,
            "seed": int(seed),
            "total_env_steps": int(total_env_steps),
            "run_dir": str(runner.run_dir),
            "diagnostics": str(variance_path),
            "dag_path": str(task["dag_path"]),
        }
    finally:
        runner.close()

    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / f"summary_{method}_random_topo_seed{seed}.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


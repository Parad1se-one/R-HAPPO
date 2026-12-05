"""Football experiment entry point via the pinned GRF_MARL stack."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from typing import Iterable

import yaml

from rhappo.envs.grf import (
    available_grf_tasks,
    collect_grf_precheck,
    get_grf_task,
    precheck_grf_task,
    write_grf_analysis_manifest,
)
from rhappo.integrations.grf_marl.bootstrap import (
    ensure_grf_marl_on_path,
    grf_marl_root,
    grf_results_root,
)
from rhappo.integrations.harl.bootstrap import repo_root


WIN_TAGS = ("win",)
GOAL_DIFF_TAG = "goal_diff"
REWARD_TAG = "reward"
ROLLOUT_RE = re.compile(r"Rollout\s+(?P<epoch>\d+), Global Step (?P<step>\d+)")
ROLLOUT_EVAL_RE = re.compile(
    r"Rollout Eval\s+(?P<epoch>\d+): average reward: (?P<reward>[-+0-9.eE]+), average win: (?P<win>[-+0-9.eE]+)"
)


def write_json(path: Path, payload: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _read_yaml(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _write_yaml(path: Path, payload: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)
    return path


def _variant_key(algo_name: str, update_order: str | None) -> str:
    if algo_name in {"happo", "rhappo"}:
        assert update_order is not None
        return f"{algo_name}_{update_order}"
    return algo_name


def _expand_arg(value: str, allowed: Iterable[str]) -> list[str]:
    allowed_values = list(allowed)
    if value == "both":
        return allowed_values
    if value not in allowed_values:
        raise ValueError(f"unsupported value={value!r}")
    return [value]


def env_steps_to_rollout_epochs(
    total_env_steps: int,
    *,
    num_workers: int,
    rollout_length: int,
) -> int:
    per_epoch = int(num_workers) * int(rollout_length)
    return max(1, math.ceil(int(total_env_steps) / max(1, per_epoch)))


def rollout_epochs_to_env_steps(
    rollout_epochs: int,
    *,
    num_workers: int,
    rollout_length: int,
) -> int:
    return int(rollout_epochs) * int(num_workers) * int(rollout_length)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def _repo_pythonpath() -> str:
    parts = [str(repo_root()), str(grf_marl_root())]
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    return os.pathsep.join(parts)


def _set_absolute_policy_dirs(config: dict[str, object]) -> None:
    for population in config.get("populations", []):
        algorithm = population.get("algorithm", {})
        policy_init_cfg = algorithm.get("policy_init_cfg", {})
        for agent_cfg in policy_init_cfg.values():
            for init_cfg in agent_cfg.get("init_cfg", []):
                policy_dir = init_cfg.get("policy_dir")
                if not policy_dir:
                    continue
                policy_path = Path(str(policy_dir))
                if not policy_path.is_absolute():
                    init_cfg["policy_dir"] = str(grf_marl_root() / policy_path)


def _override_agent0_model_dir(config: dict[str, object], model_dir: str | None) -> None:
    if not model_dir:
        return
    population = config["populations"][0]
    init_cfgs = population["algorithm"]["policy_init_cfg"]["agent_0"]["init_cfg"]
    if not init_cfgs:
        raise ValueError("agent_0 init_cfg is empty; cannot inject model_dir")
    init_cfgs[0]["strategy"] = "pretrained"
    init_cfgs[0]["policy_id"] = Path(model_dir).name
    init_cfgs[0]["policy_dir"] = str(Path(model_dir).expanduser().resolve())


def load_grf_template_config(task: str, algo_name: str) -> dict[str, object]:
    task_spec = get_grf_task(task)
    return _read_yaml(task_spec.config_path(algo_name))


def configure_grf_config(
    *,
    task: str,
    algo_name: str,
    update_order: str | None,
    seed: int,
    total_env_steps: int,
    num_workers: int,
    num_eval_rollouts: int,
    eval_interval_steps: int,
    save_interval_steps: int,
    cuda: bool,
    experiment_name_prefix: str,
    results_subdir: str,
    model_dir: str | None = None,
    resume_offset_steps: int = 0,
    resolved_scientific: dict | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    if algo_name not in {"happo", "rhappo", "mappo", "ippo"}:
        raise ValueError(f"unsupported algo_name={algo_name!r}")
    if algo_name in {"happo", "rhappo"} and update_order not in {"fixed", "shuffle"}:
        raise ValueError(f"unsupported update_order={update_order!r}")

    task_spec = get_grf_task(task)
    schedule = task_spec.load_schedule()
    config = load_grf_template_config(task, "happo" if algo_name == "rhappo" else algo_name)

    rollout_length = int(task_spec.rollout_length)
    max_rollout_epochs = env_steps_to_rollout_epochs(
        int(total_env_steps),
        num_workers=int(num_workers),
        rollout_length=rollout_length,
    )
    eval_freq = env_steps_to_rollout_epochs(
        int(eval_interval_steps),
        num_workers=int(num_workers),
        rollout_length=rollout_length,
    )
    save_interval = env_steps_to_rollout_epochs(
        int(save_interval_steps),
        num_workers=int(num_workers),
        rollout_length=rollout_length,
    )
    effective_total_env_steps = int(resume_offset_steps) + rollout_epochs_to_env_steps(
        max_rollout_epochs,
        num_workers=int(num_workers),
        rollout_length=rollout_length,
    )
    variant = _variant_key(algo_name, update_order)
    expr_name = f"{experiment_name_prefix}_{variant}_{task_spec.task}_seed{seed}"
    variant_dir = grf_results_root() / results_subdir / task_spec.task / f"{variant}_seed{seed}"
    raw_logs_root = variant_dir / "raw_logs"

    config["expr_group"] = "gr_football"
    config["expr_name"] = expr_name
    config["seed"] = int(seed)
    config["log_dir"] = str(raw_logs_root.resolve())
    config["eval_only"] = False
    config["distributed"]["auto_connect"] = False

    framework = config["framework"]
    framework["stopper"]["kwargs"]["max_steps"] = int(max_rollout_epochs)

    rollout_manager = config["rollout_manager"]
    rollout_manager["num_workers"] = int(num_workers)
    rollout_manager["seed"] = int(seed)
    rollout_manager["batch_size"] = int(num_workers)
    rollout_manager["eval_batch_size"] = int(num_eval_rollouts)
    rollout_manager["eval_freq"] = int(eval_freq)
    rollout_manager["saving_interval"] = int(save_interval)
    rollout_manager["worker"]["rollout_length"] = rollout_length
    rollout_manager["worker"]["eval_rollout_length"] = rollout_length
    scenario = rollout_manager["worker"]["envs"][0]["scenario_config"]
    scenario["env_name"] = task_spec.scenario_name
    scenario["number_of_left_players_agent_controls"] = int(task_spec.expected_left_controls)
    scenario["number_of_right_players_agent_controls"] = int(task_spec.expected_right_controls)

    evaluation_manager = config.get("evaluation_manager", {})
    evaluation_manager["num_eval_rollouts"] = int(num_eval_rollouts)
    config["evaluation_manager"] = evaluation_manager

    training_manager = config["training_manager"]
    training_manager["batch_size"] = int(num_workers)
    training_manager["master_addr"] = "127.0.0.1"
    training_manager["master_port"] = str(_find_free_port())
    training_manager["trainer"]["distributed"]["resources"]["num_gpus"] = 1 if cuda else 0
    training_manager["num_trainers"] = 1

    data_server = config["data_server"]
    data_server["table_cfg"]["rate_limiter_cfg"]["min_size"] = int(num_workers)

    algorithm = config["populations"][0]["algorithm"]
    custom_config = algorithm.setdefault("custom_config", {})
    custom_config["num_agents"] = int(task_spec.expected_left_controls)
    custom_config["use_cuda"] = bool(cuda)

    if algo_name == "happo":
        custom_config["sub_algorithm_name"] = "HAPPO"
        custom_config["seq_strategy"] = "fixed" if update_order == "fixed" else "random"
        custom_config["fixed_agent_order"] = list(schedule.topological_order)
        custom_config["use_agent_block"] = False
        custom_config.pop("block_num", None)
    elif algo_name == "rhappo":
        custom_config["sub_algorithm_name"] = "RHAPPO"
        custom_config["seq_strategy"] = "fixed"
        custom_config["update_order"] = str(update_order)
        custom_config["dag_path"] = str(task_spec.dag_path)
        custom_config["fixed_agent_order"] = list(schedule.topological_order)
        custom_config["use_agent_block"] = False
        custom_config.pop("block_num", None)
    elif algo_name == "mappo":
        custom_config["sub_algorithm_name"] = "MAPPO"
    elif algo_name == "ippo":
        custom_config["sub_algorithm_name"] = "IPPO"

    if resolved_scientific is not None:
        record = deepcopy(resolved_scientific)
        expected = {'arm': variant, 'seed': int(seed), 'requested_steps': int(total_env_steps),
            'actual_steps': effective_total_env_steps, 'workers': int(num_workers),
            'rollout_length': rollout_length, 'evaluation_rollouts': int(num_eval_rollouts),
            'evaluation_every_epochs': eval_freq}
        for key, value in expected.items():
            if record[key] != value:
                raise ValueError(f'GRF serialized {key}={record[key]!r} differs from runtime {value!r}')
        # These scientific fields are authoritative; templates supply only the
        # surrounding runtime plumbing and opponent descriptors.
        rollout_manager['worker']['envs'][0]['scenario_config'] = record['scenario']
        algorithm['model_config'] = record['model_config']
        algorithm['custom_config'] = record['algorithm_config']
        distributed = training_manager['trainer'].get('distributed')
        training_manager['trainer'] = record['optimizer']
        if distributed is not None:
            training_manager['trainer']['distributed'] = distributed

    _set_absolute_policy_dirs(config)
    _override_agent0_model_dir(config, model_dir)

    snapshot = {
        "task": task_spec.task,
        "scenario_name": task_spec.scenario_name,
        "variant": variant,
        "algo": algo_name,
        "update_order": update_order,
        "seed": int(seed),
        "requested_total_env_steps": int(total_env_steps),
        "effective_total_env_steps": int(effective_total_env_steps),
        "resume_offset_steps": int(resume_offset_steps),
        "rollout_length": rollout_length,
        "num_workers": int(num_workers),
        "max_rollout_epochs": int(max_rollout_epochs),
        "eval_freq_epochs": int(eval_freq),
        "save_interval_epochs": int(save_interval),
        "num_eval_rollouts": int(num_eval_rollouts),
        "cuda": bool(cuda),
        "expr_name": expr_name,
        "variant_dir": str(variant_dir),
        "raw_logs_root": str(raw_logs_root),
        "dag_path": str(task_spec.dag_path),
        "topological_order": list(schedule.topological_order),
        "config": config,
    }
    return config, snapshot


def _locate_run_dir(raw_logs_root: Path, expr_name: str) -> Path:
    expr_dir = raw_logs_root / "gr_football" / expr_name
    if not expr_dir.exists():
        raise FileNotFoundError(f"GRF expr dir not found: {expr_dir}")
    candidates = sorted(child for child in expr_dir.iterdir() if child.is_dir())
    if not candidates:
        raise FileNotFoundError(f"no timestamped GRF run dirs found under {expr_dir}")
    return candidates[-1]


def _extract_event_series(
    run_dir: Path,
    wanted_suffixes: Iterable[str],
    *,
    preferred_prefixes: Iterable[str] = ("RolloutEval/", "Rollout/"),
) -> list[tuple[int, float]]:
    event_files = sorted(run_dir.glob("**/events.out.tfevents.*"))
    if not event_files:
        return []
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception:
        return []
    suffixes = tuple(str(suffix) for suffix in wanted_suffixes)
    prefix_groups = tuple(str(prefix) for prefix in preferred_prefixes)
    grouped_steps: dict[str, dict[int, float]] = {prefix: {} for prefix in prefix_groups}
    for event_file in event_files:
        try:
            accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
            accumulator.Reload()
            for tag in accumulator.Tags().get("scalars", []):
                if not any(tag.endswith(f"/{suffix}") or tag.endswith(suffix) for suffix in suffixes):
                    continue
                matched_prefix = None
                for prefix in prefix_groups:
                    if tag.startswith(prefix):
                        matched_prefix = prefix
                        break
                if matched_prefix is None:
                    continue
                for event in accumulator.Scalars(tag):
                    grouped_steps[matched_prefix][int(event.step)] = float(event.value)
        except Exception:
            continue
    for prefix in prefix_groups:
        if grouped_steps[prefix]:
            return sorted(grouped_steps[prefix].items())
    return []


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> Path:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    return path


def _safe_float(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def normalize_grf_run(
    *,
    run_dir: Path,
    out_dir: Path,
    variant: str,
    seed: int,
    effective_total_env_steps: int,
    elapsed_seconds: float,
) -> tuple[Path, Path, dict[str, object]]:
    win_series = _extract_event_series(run_dir, WIN_TAGS)
    if not win_series:
        raise ValueError("Native GRF win series is required; preserve the event logs for inspection.")
    if any(not 0.0 <= float(value) <= 1.0 for _,value in win_series):
        raise ValueError("Native GRF win rates must be finite values in [0,1].")
    goal_diff_series = _extract_event_series(run_dir, (GOAL_DIFF_TAG,))
    reward_series = _extract_event_series(run_dir, (REWARD_TAG,))
    rows: list[dict[str, object]] = []
    if win_series:
        max_step = max(int(step) for step, _ in win_series)
        denom = max(1, max_step)
        goal_diff_lookup = {int(step): float(value) for step, value in goal_diff_series}
        reward_lookup = {int(step): float(value) for step, value in reward_series}
        for step, value in win_series:
            rows.append(
                {
                    "step": int(step),
                    "eval_win_rate": float(value),
                    "average_episode_length": "",
                    "goal_diff": goal_diff_lookup.get(int(step), ""),
                    "reward": reward_lookup.get(int(step), ""),
                    "elapsed_seconds": float(elapsed_seconds) * float(step) / float(denom),
                    "total_env_steps": int(effective_total_env_steps),
                }
            )
    normalized_series_path = _write_csv(
        out_dir / "normalized_series.csv",
        [
            "step",
            "eval_win_rate",
            "average_episode_length",
            "goal_diff",
            "reward",
            "elapsed_seconds",
            "total_env_steps",
        ],
        rows,
    )
    final_row = rows[-1] if rows else {}
    summary_payload = {
        "variant": variant,
        "backend": "grf_marl",
        "seed": int(seed),
        "total_env_steps": int(effective_total_env_steps),
        "elapsed_seconds": float(elapsed_seconds),
        "run_dir": str(run_dir),
        "final_eval_win_rate": final_row.get("eval_win_rate"),
        "final_goal_diff": final_row.get("goal_diff"),
        "final_reward": final_row.get("reward"),
        "normalized_series_path": str(normalized_series_path),
    }
    normalized_summary_path = write_json(out_dir / "normalized_summary.json", summary_payload)
    return normalized_summary_path, normalized_series_path, summary_payload


def _run_grf_child(
    config_path: Path,
    *,
    live_progress_path: Path,
    total_env_steps: int,
    max_rollout_epochs: int,
) -> None:
    ensure_grf_marl_on_path()
    env = os.environ.copy()
    env["PYTHONPATH"] = _repo_pythonpath()
    command = [
        sys.executable,
        "-u",
        "-m",
        "light_malib.main_pbt",
        "--config",
        str(config_path),
    ]
    live_progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress = {
        "step": 0,
        "total_env_steps": int(total_env_steps),
        "rollout_epoch": 0,
        "max_rollout_epochs": int(max_rollout_epochs),
        "eval_win_rate": None,
        "eval_reward": None,
        "last_log_update_ts": None,
        "elapsed_seconds": 0.0,
        "state": "running",
    }
    start = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=grf_marl_root(),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    assert process.stdout is not None
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
            now_ts = time.time()
            progress["last_log_update_ts"] = now_ts
            progress["elapsed_seconds"] = max(0.0, time.monotonic() - start)
            rollout_match = ROLLOUT_RE.search(line)
            if rollout_match:
                progress["rollout_epoch"] = int(rollout_match.group("epoch"))
                progress["step"] = max(progress['step'], int(rollout_match.group('step')))
            eval_match = ROLLOUT_EVAL_RE.search(line)
            if eval_match:
                parsed_reward = _safe_float(eval_match.group("reward"))
                parsed_win = _safe_float(eval_match.group("win"))
                if parsed_reward is not None:
                    progress["eval_reward"] = parsed_reward
                if parsed_win is not None:
                    progress["eval_win_rate"] = parsed_win
            if rollout_match or eval_match:
                write_json(live_progress_path, progress)
    finally:
        # The child owns its own session; cancellation only terminates that
        # process group and its simulator workers.
        error_kind = sys.exc_info()[0]
        if error_kind is not None and process.poll() is None:
            import signal
            try: os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError: pass
        try:
            return_code = process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            import signal
            try: os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            return_code = process.wait(timeout=10)
        finally:
            if process.stdout is not None:
                process.stdout.close()
        if error_kind is not None:
            progress.update(state='interrupted' if issubclass(error_kind, (KeyboardInterrupt, SystemExit)) else 'failed',
                elapsed_seconds=max(0.0, time.monotonic() - start), last_log_update_ts=time.time())
            write_json(live_progress_path, progress)
    progress["elapsed_seconds"] = max(0.0, time.monotonic() - start)
    progress["last_log_update_ts"] = time.time()
    if return_code == 0 and progress['step'] >= total_env_steps:
        progress["state"] = "done"
    else:
        progress["state"] = "failed"
    write_json(live_progress_path, progress)
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)
    if progress['step'] < total_env_steps:
        raise RuntimeError(f'GRF exited before observed step budget: {progress["step"]}/{total_env_steps}')
    return progress


def run_suite(
    *,
    algo: str,
    update_order: str,
    task: str,
    seed: int,
    total_env_steps: int,
    num_workers: int,
    num_eval_rollouts: int,
    eval_interval_steps: int,
    save_interval_steps: int,
    cuda: bool,
    results_subdir: str,
    experiment_name_prefix: str,
    model_dir: str | None,
    resume_offset_steps: int,
    resolved_scientific: dict | None = None,
) -> dict[str, object]:
    outputs: dict[str, dict[str, object]] = {}
    algo_values = _expand_arg(algo, ("happo", "rhappo", "mappo", "ippo"))
    order_values = _expand_arg(update_order, ("fixed", "shuffle"))
    for algo_name in algo_values:
        relevant_orders = order_values if algo_name in {"happo", "rhappo"} else [None]
        for order_name in relevant_orders:
            variant = _variant_key(algo_name, order_name)
            config, snapshot = configure_grf_config(
                task=task,
                algo_name=algo_name,
                update_order=order_name,
                seed=seed,
                total_env_steps=total_env_steps,
                num_workers=num_workers,
                num_eval_rollouts=num_eval_rollouts,
                eval_interval_steps=eval_interval_steps,
                save_interval_steps=save_interval_steps,
                cuda=cuda,
                experiment_name_prefix=experiment_name_prefix,
                results_subdir=results_subdir,
                model_dir=model_dir,
                resume_offset_steps=resume_offset_steps,
                resolved_scientific=resolved_scientific,
            )
            variant_dir = Path(snapshot["variant_dir"])
            config_path = _write_yaml(variant_dir / "generated_config.yaml", config)
            config_snapshot_path = write_json(variant_dir / "config_snapshot.json", snapshot)
            write_grf_analysis_manifest(get_grf_task(task), output_path=variant_dir / "analysis_manifest.json")

            start = time.monotonic()
            progress = _run_grf_child(
                config_path,
                live_progress_path=variant_dir / "live_progress.json",
                total_env_steps=int(snapshot["effective_total_env_steps"]),
                max_rollout_epochs=int(snapshot["max_rollout_epochs"]),
            )
            elapsed_seconds = max(0.0, time.monotonic() - start)
            run_dir = _locate_run_dir(Path(snapshot["raw_logs_root"]), str(snapshot["expr_name"]))
            normalized_summary_path, normalized_series_path, normalized_payload = normalize_grf_run(
                run_dir=run_dir,
                out_dir=variant_dir,
                variant=variant,
                seed=seed,
                effective_total_env_steps=int(snapshot["effective_total_env_steps"]),
                elapsed_seconds=elapsed_seconds,
            )
            summary_path = write_json(
                variant_dir / "summary.json",
                {
                    "task": task,
                    "variant": variant,
                    "seed": int(seed),
                    "algo": algo_name,
                    "update_order": order_name,
                    "run_dir": str(run_dir),
                    "config_path": str(config_path),
                    "config_snapshot_path": str(config_snapshot_path),
                    "live_progress_path": str(variant_dir / "live_progress.json"),
                    "normalized_summary_path": str(normalized_summary_path),
                    "normalized_series_path": str(normalized_series_path),
                    "elapsed_seconds": elapsed_seconds,
                    "requested_total_env_steps": int(total_env_steps),
                    "effective_total_env_steps": int(snapshot["effective_total_env_steps"]),
                    "resume_offset_steps": int(resume_offset_steps),
                    "final_eval_win_rate": normalized_payload.get("final_eval_win_rate"),
                    "final_reward": normalized_payload.get("final_reward"),
                },
            )
            outputs[variant] = {
                "run_dir": str(run_dir),
                "summary_path": str(summary_path),
                "normalized_summary_path": str(normalized_summary_path),
                "normalized_series_path": str(normalized_series_path),
                'actual_steps': progress['step'],
            }
    return outputs


"""Official A2PO paper configuration, independently inspectable without SC2."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
import yaml
from rhappo.envs.smac import SMACTaskSpec
from .bootstrap import a2po_root, ensure_a2po_on_path
ensure_a2po_on_path()
from onpolicy.config import get_config
from onpolicy.smac_config import parse_args

DEFAULT_A2PO_OTHER_CLIP_PARAM = 0.1
VALID_A2PO_ORDER_STRATEGIES = ("fixed", "shuffle", "semi_greedy", "greedy")
def normalize_a2po_order_strategy(strategy: str) -> str:
    normalized = str(strategy).strip().lower()
    if normalized == "random":
        normalized = "shuffle"
    if normalized == "cyclic":
        normalized = "fixed"
    if normalized not in VALID_A2PO_ORDER_STRATEGIES:
        raise ValueError(f"unsupported A2PO order strategy: {strategy!r}")
    return normalized
def _official_seq_strategy(update_order: str) -> str:
    resolved = normalize_a2po_order_strategy(update_order)
    return {
        "fixed": "cyclic",
        "shuffle": "random",
        "semi_greedy": "semi_greedy",
        "greedy": "greedy",
    }[resolved]
def _episode_length_for_threads(n_rollout_threads: int) -> int:
    return max(1, 3200 // int(n_rollout_threads))
def _episode_interval_from_steps(
    requested_steps: int,
    episode_length: int,
    n_rollout_threads: int,
) -> int:
    per_update = max(1, int(episode_length) * int(n_rollout_threads))
    return max(1, int(requested_steps) // per_update)
def _yaml_overrides(map_name: str) -> dict[str, Any]:
    config_path = a2po_root() / "onpolicy" / "config" / "smac.yaml"
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return dict(payload[map_name])
def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(inner) for inner in value]
    return str(value)
def build_official_a2po_args(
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
    variance_output_path: str | None = None,
    variance_log_interval: int | None = None,
    official_faithful: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Build a namespace aligned with the official A2PO SMAC runner."""

    if algo_name not in {"a2po", "r_a2po"}:
        raise ValueError(f"unsupported official A2PO algo_name={algo_name!r}")

    parser = get_config()
    episode_length = _episode_length_for_threads(n_rollout_threads)
    all_args = parse_args(
        [
            "--env_name",
            "StarCraft2",
            "--algorithm_name",
            "rmappo",
            "--experiment_name",
            exp_name,
            "--map_name",
            task_spec.map_name,
            "--seed",
            str(seed),
            "--n_rollout_threads",
            str(n_rollout_threads),
            "--episode_length",
            str(episode_length),
            "--use_eval",
            "True" if use_eval else "False",
            "--use_aim",
            "False",
            "--use_sacred",
            "False",
            "--cuda",
            "True" if cuda else "False",
        ],
        parser,
    )

    for key, value in _yaml_overrides(task_spec.map_name).items():
        setattr(all_args, key, value)

    seq_strategy = _official_seq_strategy(update_order)
    all_args.env_name = "StarCraft2"
    all_args.algorithm_name = "rmappo"
    all_args.experiment_name = exp_name
    all_args.map_name = task_spec.map_name
    all_args.seed = int(seed)
    all_args.n_rollout_threads = int(n_rollout_threads)
    all_args.n_eval_rollout_threads = 10
    all_args.num_env_steps = int(total_env_steps)
    all_args.episode_length = int(episode_length)
    all_args.use_eval = bool(use_eval)
    all_args.eval_episodes = 32 if official_faithful else 40
    interval = _episode_interval_from_steps(
        log_interval, all_args.episode_length, all_args.n_rollout_threads
    )
    all_args.log_interval = int(interval)
    all_args.eval_interval = int(interval)
    all_args.model_dir = model_dir
    all_args.cuda = bool(cuda)
    all_args.use_aim = False
    all_args.use_sacred = False
    all_args.aim_repo = None
    all_args.ppo_epoch = 5
    all_args.clip_param = 0.2
    all_args.others_clip_param = 0.1
    all_args.use_sequential = True
    all_args.adv = "gae_trace"
    all_args.use_gae = False
    all_args.use_gae_trace = True
    all_args.gae_lambda = 0.95
    all_args.loop_order = "ppo"
    all_args.agent_loop_first = False
    all_args.ppo_loop_first = True
    all_args.seq_strategy = seq_strategy
    all_args.use_two_stage = True
    all_args.clip_param_tuner = True
    all_args.clip_param_weight_rp = True
    all_args.clip_others = True
    all_args.clip_others_indvd = False
    all_args.clip_before_prod = False
    all_args.use_agent_block = True
    all_args.use_cum_sequence = True
    all_args.block_num = 3
    all_args.use_recurrent_policy = True
    all_args.use_naive_recurrent_policy = False
    all_args.share_policy = True
    all_args.use_centralized_V = True
    if official_faithful:
        all_args.n_training_threads = 16
        all_args.n_eval_rollout_threads = 1
        all_args.use_aim = True
    all_args.rhappo_dag_path = str(task_spec.dag_path)
    all_args.rhappo_partition = task_spec.partition
    all_args.rhappo_algo_name = algo_name
    all_args.variance_output_path = variance_output_path
    all_args.variance_log_interval = int(variance_log_interval or log_interval)
    setattr(all_args, all_args.seq_strategy + "_sequence", True)

    config_snapshot = {
        "env_name": all_args.env_name,
        "algorithm_name": all_args.algorithm_name,
        "experiment_name": all_args.experiment_name,
        "map_name": all_args.map_name,
        "seed": int(all_args.seed),
        "n_rollout_threads": int(all_args.n_rollout_threads),
        "n_eval_rollout_threads": int(all_args.n_eval_rollout_threads),
        "num_env_steps": int(all_args.num_env_steps),
        "episode_length": int(all_args.episode_length),
        "use_eval": bool(all_args.use_eval),
        "eval_episodes": int(all_args.eval_episodes),
        "log_interval": int(all_args.log_interval),
        "eval_interval": int(all_args.eval_interval),
        "official_faithful": bool(official_faithful),
        "clip_param": float(all_args.clip_param),
        "others_clip_param": float(all_args.others_clip_param),
        "use_sequential": bool(all_args.use_sequential),
        "adv": all_args.adv,
        "use_gae_trace": bool(all_args.use_gae_trace),
        "loop_order": all_args.loop_order,
        "seq_strategy": all_args.seq_strategy,
        "use_two_stage": bool(all_args.use_two_stage),
        "clip_param_tuner": bool(all_args.clip_param_tuner),
        "clip_param_weight_rp": bool(all_args.clip_param_weight_rp),
        "clip_others": bool(all_args.clip_others),
        "clip_before_prod": bool(all_args.clip_before_prod),
        "use_agent_block": bool(all_args.use_agent_block),
        "use_cum_sequence": bool(all_args.use_cum_sequence),
        "block_num": int(all_args.block_num),
        "share_policy": bool(all_args.share_policy),
        "use_recurrent_policy": bool(all_args.use_recurrent_policy),
        "model_dir": model_dir,
        "rhappo_dag_path": str(all_args.rhappo_dag_path),
        "rhappo_partition": all_args.rhappo_partition,
        "rhappo_algo_name": all_args.rhappo_algo_name,
        "variance_output_path": variance_output_path,
        "variance_log_interval": int(all_args.variance_log_interval),
    }
    return all_args, _jsonable(config_snapshot)

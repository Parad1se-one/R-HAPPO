"""Official A2PO SMAC integration and rooted-forest compatibility overlay.

Paper map
---------
The official A2PO trainer supplies the baseline in the main paper's
compatibility row. ``RootedForestA2POTrainer`` changes only the other-agent
conditioning mask: ``build_rooted_forest_condition_mask`` keeps the current
agent and its ancestors, matching Algorithm 1 (``alg:rhappo``), while A2PO
retains its official order, GAE-trace, two-stage update, and ratio clipping.
Those operations are outside Theorem (``thm:rb``), so A2PO/R-A2PO is reported
as a compatibility boundary rather than a theorem-backed return claim.
"""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from argparse import Namespace
from copy import deepcopy
import csv
from pathlib import Path
import json
import math
import socket
from typing import Any, Sequence

import numpy as np
import torch
import yaml

from rhappo.envs.smac import SMACTaskSpec
from rhappo.integrations.a2po_official.bootstrap import (
    a2po_root,
    ensure_a2po_on_path,
)
from rhappo.integrations.harl.bootstrap import results_root
from rhappo.utils.dag_utils import RootedForestSpec, load_rooted_forest_spec
from rhappo.utils.metrics import (
    compare_ratio_statistics,
    compare_weighted_advantage_statistics,
)


ensure_a2po_on_path()

from .configuration import (DEFAULT_A2PO_OTHER_CLIP_PARAM, VALID_A2PO_ORDER_STRATEGIES, _episode_interval_from_steps, _episode_length_for_threads, _jsonable, _official_seq_strategy, _yaml_overrides, build_official_a2po_args, normalize_a2po_order_strategy)

from onpolicy.envs.starcraft2.smac_maps import get_map_params
from onpolicy.exp_utils import SacredAimExperiment
from onpolicy.runner.smac_runner import SMACRunner
from onpolicy.scripts.train.train_smac import make_eval_env, make_train_env
from onpolicy.train_utils.setup_seed import setup_seed
import onpolicy.algorithms.r_mappo.r_mappo as official_r_mappo




def clip_other_agent_factor(
    factor: np.ndarray,
    other_clip_param: float = DEFAULT_A2PO_OTHER_CLIP_PARAM,
) -> np.ndarray:
    """Clip the product of updated other-agent ratios around one."""

    return np.clip(
        np.asarray(factor, dtype=np.float32),
        1.0 - float(other_clip_param),
        1.0 + float(other_clip_param),
    ).astype(np.float32, copy=False)




def build_a2po_order(
    scores: Sequence[float],
    *,
    strategy: str,
) -> list[int]:
    """Build the sequential update order used by official A2PO."""

    resolved_strategy = normalize_a2po_order_strategy(strategy)
    scores_array = np.asarray(scores, dtype=np.float32)
    num_agents = int(scores_array.shape[0])
    ranked = sorted(
        range(num_agents),
        key=lambda agent_id: (-float(scores_array[agent_id]), int(agent_id)),
    )

    if resolved_strategy == "fixed":
        return list(range(num_agents))
    if resolved_strategy == "shuffle":
        return list(np.random.permutation(num_agents))
    if resolved_strategy == "greedy":
        return ranked

    remaining = list(ranked)
    order: list[int] = []
    greedy_turn = True
    while remaining:
        if greedy_turn:
            order.append(remaining.pop(0))
        else:
            order.append(remaining.pop(int(np.random.randint(len(remaining)))))
        greedy_turn = not greedy_turn
    return order


def build_rooted_forest_condition_mask(
    schedule: RootedForestSpec,
    agent_ids: Sequence[int] | np.ndarray,
    *,
    include_self: bool = True,
) -> np.ndarray:
    """Build Algorithm 1's ancestor-retention mask for official A2PO.

    ``include_self=True`` follows A2PO's joint-mask convention; the
    predecessor portion of each row is exactly the forest ancestor set.
    """

    ids = np.asarray(agent_ids, dtype=np.int64).reshape(-1)
    mask = np.zeros((len(ids), schedule.num_agents), dtype=np.float32)
    for row_index, agent_id in enumerate(ids.tolist()):
        if include_self:
            mask[row_index, int(agent_id)] = 1.0
        for ancestor_id in schedule.ancestors[int(agent_id)]:
            mask[row_index, int(ancestor_id)] = 1.0
    return mask














class RootedForestA2POTrainer(official_r_mappo.R_MAPPO):
    """Official A2PO trainer with rooted-forest conditioning masks."""

    def __init__(self, args, policy, device=torch.device("cpu")):
        self.schedule_spec = load_rooted_forest_spec(getattr(args, "rhappo_dag_path"))
        self.variance_log_interval = max(
            1, int(getattr(args, "variance_log_interval", 10_000))
        )
        self.variance_output_path = Path(
            getattr(args, "variance_output_path", None)
            or results_root() / "diagnostics" / "ratios.csv"
        )
        self._last_variance_log_step = 0
        super().__init__(args, policy, device=device)
        if int(self.num_agents) != int(self.schedule_spec.num_agents):
            raise ValueError(
                f"R-A2PO DAG num_agents={self.schedule_spec.num_agents} does not "
                f"match SMAC num_agents={self.num_agents}"
            )

    def _forest_agent_mask(self, agent_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        return build_rooted_forest_condition_mask(
            self.schedule_spec,
            agent_ids,
            include_self=True,
        )

    def _all_forest_agent_mask(self) -> np.ndarray:
        return self._forest_agent_mask(np.arange(self.num_agents, dtype=np.int64))

    def _get_agent_mask(self, seq_id: int = None, agent_sequence: np.ndarray = None) -> np.ndarray:
        # Algorithm 1, lines 3--4: replace all-predecessor conditioning by the
        # current target's ancestor mask.
        if self._use_MA_ratio:
            return np.ones((self.num_agents, self.num_agents), dtype=np.float32)
        if self._use_sequential:
            if seq_id is None:
                return self._all_forest_agent_mask()
            if self._share_policy:
                return self._forest_agent_mask(np.asarray(agent_sequence[seq_id]))
        return super()._get_agent_mask(seq_id=seq_id, agent_sequence=agent_sequence)

    def some_agent_ppo_update(
        self,
        agent_ids: np.ndarray,
        agent_mask: np.ndarray,
        sample,
        update_actor: bool = True,
        agent_order: int = None,
    ):
        # Enforce the Algorithm 1 mask at the final PPO call site so an
        # upstream official-A2PO branch cannot restore dense conditioning.
        del agent_mask
        return super().some_agent_ppo_update(
            agent_ids,
            self._forest_agent_mask(agent_ids),
            sample,
            update_actor=update_actor,
            agent_order=agent_order,
        )

    def task_label_from_env_args(self) -> str:
        return str(
            getattr(self.all_args, "map_name", None)
            or getattr(self.all_args, "scenario", None)
            or "unknown"
        )

    def _partition_label(self) -> str:
        return str(getattr(self.all_args, "rhappo_partition", "default"))

    def _log_ratio_row(
        self,
        agent_id: int,
        happo_factor: np.ndarray,
        ancestor_factor: np.ndarray,
        agent_advantages: np.ndarray,
        active_mask: np.ndarray,
        step: int,
        happo_cond_set_size: int,
    ) -> dict[str, object]:
        comparison = compare_ratio_statistics(
            happo_factor.reshape(-1), ancestor_factor.reshape(-1)
        )
        advantage_stats = compare_weighted_advantage_statistics(
            happo_factor.reshape(-1),
            ancestor_factor.reshape(-1),
            agent_advantages.reshape(-1),
            active_mask=active_mask.reshape(-1),
        )
        return {
            "step": int(step),
            "seed": int(self.all_args.seed),
            "task": self.task_label_from_env_args(),
            "partition": self._partition_label(),
            "agent": int(agent_id),
            "agent_name": self.schedule_spec.agent_names[agent_id],
            "cond_set_size_happo": int(happo_cond_set_size),
            "cond_set_size_anc": int(len(self.schedule_spec.ancestors[agent_id])),
            "ratio_happo_mean": comparison["happo_mean"],
            "ratio_happo_var": comparison["happo_variance"],
            "ratio_happo_ess": comparison["happo_ess"],
            "ratio_anc_mean": comparison["ancestor_mean"],
            "ratio_anc_var": comparison["ancestor_variance"],
            "ratio_anc_ess": comparison["ancestor_ess"],
            "variance_ratio": comparison["variance_ratio"],
            "ess_ratio": comparison["ess_ratio"],
            "adv_happo_var": advantage_stats["happo_variance"],
            "adv_anc_var": advantage_stats["ancestor_variance"],
            "adv_variance_ratio": advantage_stats["variance_ratio"],
        }

    def _append_variance_rows(self, rows: list[dict[str, object]]) -> None:
        if not rows:
            return
        self.variance_output_path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = self.variance_output_path.exists()
        fieldnames = list(rows[0].keys())
        with self.variance_output_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerows(rows)

    def _collect_variance_rows(
        self,
        buffer,
        step: int,
    ) -> list[dict[str, object]]:
        advantages = self._get_advantages(buffer)
        rows: list[dict[str, object]] = []
        for agent_id in range(self.num_agents):
            target_agent_ids = np.array([agent_id], dtype=np.int64)
            happo_mask = np.ones((1, self.num_agents), dtype=np.float32)
            happo_mask[0, agent_id] = 0.0
            forest_mask = build_rooted_forest_condition_mask(
                self.schedule_spec,
                target_agent_ids,
                include_self=False,
            )
            happo_ratios, happo_joint = buffer.some_agent_compute_ratios_from_current_policy(
                self.policy,
                target_agent_ids,
                happo_mask,
            )
            anc_ratios, anc_joint = buffer.some_agent_compute_ratios_from_current_policy(
                self.policy,
                target_agent_ids,
                forest_mask,
            )
            del happo_ratios, anc_ratios
            agent_advantages = advantages[:, :, agent_id].copy()
            rows.append(
                self._log_ratio_row(
                    agent_id,
                    happo_joint,
                    anc_joint,
                    agent_advantages,
                    buffer.active_masks[:-1, :, agent_id].copy(),
                    step,
                    happo_cond_set_size=int(self.num_agents - 1),
                )
            )
        return rows

    def _maybe_flush_variance_rows(self, buffer, episode: int | None) -> None:
        if episode is None:
            return
        current_step = (
            (int(episode) + 1)
            * int(self.all_args.episode_length)
            * int(self.all_args.n_rollout_threads)
        )
        if (
            current_step - self._last_variance_log_step < self.variance_log_interval
            and int(episode) + 1 < int(getattr(self.all_args, "n_episode", episode + 1))
        ):
            return
        rows = self._collect_variance_rows(buffer, current_step)
        self._append_variance_rows(rows)
        self._last_variance_log_step = current_step

    def sequential_train(self, buffer, update_actor: bool = True, episode: int | None = None):
        original_get_agent_mask = self._get_agent_mask

        def _patched_agent_mask(seq_id: int = None, agent_sequence: np.ndarray = None):
            if seq_id is None:
                return self._all_forest_agent_mask()
            if agent_sequence is not None:
                return self._forest_agent_mask(np.asarray(agent_sequence[seq_id]))
            return original_get_agent_mask(seq_id=seq_id, agent_sequence=agent_sequence)

        # Scope the Algorithm 1 mask to one official sequential_train call; the
        # finally block restores the third-party trainer.
        self._get_agent_mask = _patched_agent_mask  # type: ignore[assignment]
        try:
            train_info = super().sequential_train(
                buffer,
                update_actor=update_actor,
                episode=episode,
            )
            self._maybe_flush_variance_rows(buffer, episode)
            return train_info
        finally:
            self._get_agent_mask = original_get_agent_mask  # type: ignore[assignment]


class OfficialA2POSMACHarness:
    """In-process wrapper around the official A2PO SMAC runner."""

    def __init__(
        self,
        *,
        all_args,
        run_dir: Path,
        trainer_cls: type[official_r_mappo.R_MAPPO],
    ) -> None:
        self.all_args = all_args
        self.run_dir = Path(run_dir)
        self.trainer_cls = trainer_cls
        self.runner = None
        self.envs = None
        self.eval_envs = None

    def _device(self) -> torch.device:
        if bool(self.all_args.cuda) and torch.cuda.is_available():
            device = torch.device("cuda:0")
            torch.set_num_threads(int(self.all_args.n_training_threads))
            if bool(self.all_args.cuda_deterministic):
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
            return device
        device = torch.device("cpu")
        torch.set_num_threads(int(self.all_args.n_training_threads))
        return device

    @contextmanager
    def _patched_trainer(self):
        previous = official_r_mappo.R_MAPPO
        official_r_mappo.R_MAPPO = self.trainer_cls
        try:
            yield
        finally:
            official_r_mappo.R_MAPPO = previous

    def run(self) -> Path:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        device = self._device()
        setup_seed(int(self.all_args.seed))
        with ExitStack() as cleanup:
            self.envs = make_train_env(self.all_args)
            cleanup.callback(self.envs.close)
            self.eval_envs = make_eval_env(self.all_args) if self.all_args.use_eval else None
            if self.eval_envs is not None and self.eval_envs is not self.envs:
                cleanup.callback(self.eval_envs.close)
            num_agents = int(get_map_params(self.all_args.map_name)['n_agents'])
            self.all_args.num_agents = num_agents
            self.all_args.device = device
            self.all_args.run_dir = self.run_dir
            self.all_args.n_episode = (int(self.all_args.num_env_steps)
                // int(self.all_args.episode_length) // int(self.all_args.n_rollout_threads))
            self.all_args.code_dir = str(a2po_root() / 'onpolicy')
            self.all_args.host = socket.gethostname()
            logger = SacredAimExperiment(
                f'{self.all_args.map_name}_{self.all_args.experiment_name}',
                str(a2po_root() / 'onpolicy'), False, self.run_dir / 'logs', False, None, True)
            cleanup.callback(logger.close)
            logger.set_config(self.all_args.__dict__.copy())
            logger.set_tag(f'{self.all_args.experiment_name}_seed_{self.all_args.seed}')
            config = {'all_args': self.all_args, 'envs': self.envs,
                'eval_envs': self.eval_envs, 'num_agents': num_agents,
                'device': device, 'run_dir': self.run_dir, 'logger': logger}
            with self._patched_trainer():
                self.runner = SMACRunner(config)
                self.runner.run()
            return self.run_dir


def run_resolved_a2po_smac(configuration, method, output):
    """Consume the serialized official namespace without rebuilding defaults."""
    args = Namespace(**deepcopy(configuration['official_args']))
    (output/'official_snapshot.json').write_text(
        json.dumps(configuration['official_snapshot'], indent=2) + '\n')
    trainer = RootedForestA2POTrainer if method == 'r_a2po' else official_r_mappo.R_MAPPO
    harness = OfficialA2POSMACHarness(all_args=args, run_dir=output/'training', trainer_cls=trainer)
    harness.run()
    steps = args.n_episode * args.episode_length * args.n_rollout_threads
    return int(steps), 'completed_official_a2po_loop'


def run_official_a2po_smac(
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
    model_dir: str | None = None,
    variance_output_path: str | None = None,
    variance_log_interval: int | None = None,
    official_faithful: bool = True,
) -> tuple[Path, Path]:
    """Run official A2PO or rooted-forest A2PO inside the current job directory."""

    if not official_faithful:
        raise ValueError("The paper release uses the official-faithful A2PO protocol.")
    all_args, config_snapshot = build_official_a2po_args(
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
        variance_output_path=variance_output_path,
        variance_log_interval=variance_log_interval,
        official_faithful=official_faithful,
    )
    out_dir = results_root() / results_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    config_snapshot_path = out_dir / f"config_snapshot_{algo_name}_seed{seed}.json"
    config_snapshot_path.write_text(
        json.dumps(config_snapshot, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    run_dir = out_dir / f"{algo_name}_{task_spec.partition}_seed{seed}"
    harness = OfficialA2POSMACHarness(
        all_args=all_args,
        run_dir=run_dir,
        trainer_cls=(
            RootedForestA2POTrainer
            if algo_name == "r_a2po"
            else official_r_mappo.R_MAPPO
        ),
    )
    return harness.run(), config_snapshot_path

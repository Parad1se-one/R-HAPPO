"""R-HAPPO runner implemented as a thin HARL overlay.

Paper map
---------
``RHAPPOHARunner.train`` is main-paper Algorithm 1 (``alg:rhappo``): choose a
legal order (line 1), initialize products (line 2), train with the retained
factor (lines 3--4), recompute the new-to-old ratio (line 5), propagate it
(lines 6--8), and update the unchanged critic (line 9). ``predecessor`` is the
matched HAPPO control, ``ancestor`` is the forest method, and ``dag_safe`` is
the Eq. (``eq:dag-safe-set``) general-DAG extension. Diagnostic rows implement
experimental question Q2; they do not assert Theorem (``thm:rb``) for the
practical clipped, centralized-GAE update (supplement Eq. ``eq:gap``).
"""

from __future__ import annotations

import csv
from pathlib import Path
import random
import time
from typing import Iterable

import numpy as np
import torch

from rhappo.integrations.harl.bootstrap import (
    ensure_harl_on_path,
    repo_root,
    results_root,
)
from rhappo.utils.dag_utils import (
    RootedForestSpec,
    descendant_priority_scores,
    load_rooted_forest_spec,
    sample_priority_topological_order,
    sample_topological_order,
    sample_weighted_topological_order,
)
from rhappo.utils.metrics import (
    compare_clipped_surrogate_statistics,
    compare_ratio_statistics,
    compare_weighted_advantage_statistics,
    finite_metric_dict,
)

ensure_harl_on_path()

from harl.algorithms.actors import ALGO_REGISTRY
from harl.runners.on_policy_ha_runner import OnPolicyHARunner
from harl.utils.trans_tools import _t2n


ALGO_REGISTRY.setdefault("rhappo", ALGO_REGISTRY["happo"])


class RHAPPOHARunner(OnPolicyHARunner):
    """HARL on-policy HA runner with predecessor, ancestor, or DAG-safe factors."""

    @staticmethod
    def _normalize_priority_scores(
        scores: dict[int, int | float]
    ) -> dict[int, float]:
        if not scores:
            return {}
        max_score = max(float(value) for value in scores.values())
        if max_score <= 0.0:
            return {node: 0.0 for node in scores}
        return {node: float(value) / max_score for node, value in scores.items()}

    def __init__(
        self,
        args,
        algo_args,
        env_args,
        *,
        dag_path: str | Path,
        variance_log_interval: int = 10_000,
        variance_output_path: str | Path | None = None,
        allow_non_forest: bool = False,
        factor_strategy: str | None = None,
    ):
        if args.get("env") == "mamujoco":
            from rhappo.integrations.harl.mamujoco_compat import (
                install_mamujoco_compat,
            )

            install_mamujoco_compat()
        self.schedule_spec: RootedForestSpec = load_rooted_forest_spec(
            dag_path,
            allow_non_forest=allow_non_forest,
        )
        if not self.schedule_spec.trainable:
            raise ValueError(f"{dag_path} is analysis-only and cannot be trained")

        self.variance_log_interval = max(1, int(variance_log_interval))
        self.variance_output_path = Path(
            variance_output_path
            or results_root() / "diagnostics" / "ratios.csv"
        )
        self._total_env_steps = 0
        self._last_variance_log_step = 0
        self._latest_ratio_rows: list[dict[str, object]] = []
        algo_config = algo_args.get("algo", {})
        default_order_strategy = "fixed" if algo_config.get("fixed_order") else "shuffle"
        self.rhappo_order_strategy = str(
            algo_config.get("rhappo_order_strategy", default_order_strategy)
        )
        self.factor_strategy = str(
            factor_strategy or algo_config.get("rhappo_factor_strategy", "ancestor")
        )
        if self.factor_strategy not in {"predecessor", "ancestor", "dag_safe"}:
            raise ValueError(
                f"unsupported factor_strategy={self.factor_strategy!r}"
            )
        if self.factor_strategy == "dag_safe" and self.rhappo_order_strategy in {
            "full_shuffle",
            "random_all",
        }:
            raise ValueError(
                "factor_strategy='dag_safe' requires a topological update order; "
                f"got rhappo_order_strategy={self.rhappo_order_strategy!r}"
            )
        base_seed = int(algo_args["seed"]["seed"])
        self.order_seed = int(
            algo_config.get("rhappo_order_seed", base_seed + 1_000_003)
        )
        self._order_rng = random.Random(self.order_seed)
        self._priority_desc_scores = descendant_priority_scores(
            self.schedule_spec.adjacency
        )
        self._priority_desc_soft_scores = self._normalize_priority_scores(
            self._priority_desc_scores
        )
        self.rhappo_priority_temperature = float(
            algo_config.get("rhappo_priority_temperature", 1.0)
        )
        self.rhappo_priority_uniform_mix = float(
            algo_config.get("rhappo_priority_uniform_mix", 0.15)
        )
        super().__init__(args, algo_args, env_args)

        if self.num_agents != self.schedule_spec.num_agents:
            raise ValueError(
                f"DAG has {self.schedule_spec.num_agents} agents but HARL env exposes {self.num_agents}"
            )

    @staticmethod
    def task_label_from_env_args(env_args: dict[str, object]) -> str:
        return str(
            env_args.get("scenario")
            or env_args.get("map_name")
            or env_args.get("task")
            or env_args.get("env_name")
            or "unknown"
        )

    def _partition_label(self) -> str:
        return str(
            self.env_args.get(
                "rhappo_partition",
                self.schedule_spec.metadata.get("partition", "default"),
            )
        )

    def _empty_factor(self) -> np.ndarray:
        return np.ones(
            (
                self.algo_args["train"]["episode_length"],
                self.algo_args["train"]["n_rollout_threads"],
                1,
            ),
            dtype=np.float32,
        )

    def _compute_advantages(self) -> np.ndarray:
        if self.value_normalizer is not None:
            advantages = self.critic_buffer.returns[
                :-1
            ] - self.value_normalizer.denormalize(self.critic_buffer.value_preds[:-1])
        else:
            advantages = (
                self.critic_buffer.returns[:-1] - self.critic_buffer.value_preds[:-1]
            )

        if self.state_type == "FP":
            active_masks_collector = [
                self.actor_buffer[i].active_masks for i in range(self.num_agents)
            ]
            active_masks_array = np.stack(active_masks_collector, axis=2)
            advantages_copy = advantages.copy()
            advantages_copy[active_masks_array[:-1] == 0.0] = np.nan
            mean_advantages = np.nanmean(advantages_copy)
            std_advantages = np.nanstd(advantages_copy)
            advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)

        return advantages

    def _evaluate_action_log_probs(self, agent_id: int):
        available_actions = (
            None
            if self.actor_buffer[agent_id].available_actions is None
            else self.actor_buffer[agent_id]
            .available_actions[:-1]
            .reshape(-1, *self.actor_buffer[agent_id].available_actions.shape[2:])
        )
        action_log_probs, _, _ = self.actor[agent_id].evaluate_actions(
            self.actor_buffer[agent_id]
            .obs[:-1]
            .reshape(-1, *self.actor_buffer[agent_id].obs.shape[2:]),
            self.actor_buffer[agent_id]
            .rnn_states[0:1]
            .reshape(-1, *self.actor_buffer[agent_id].rnn_states.shape[2:]),
            self.actor_buffer[agent_id].actions.reshape(
                -1, *self.actor_buffer[agent_id].actions.shape[2:]
            ),
            self.actor_buffer[agent_id]
            .masks[:-1]
            .reshape(-1, *self.actor_buffer[agent_id].masks.shape[2:]),
            available_actions,
            self.actor_buffer[agent_id]
            .active_masks[:-1]
            .reshape(-1, *self.actor_buffer[agent_id].active_masks.shape[2:]),
        )
        return action_log_probs

    def _log_ratio_row(
        self,
        agent_id: int,
        happo_factor: np.ndarray,
        restricted_factor: np.ndarray,
        agent_advantages: np.ndarray,
        step: int,
        happo_cond_set_size: int,
        restricted_cond_set_size: int,
        current_ratio: np.ndarray,
        actor_update_seconds: float,
    ) -> dict[str, object]:
        comparison = compare_ratio_statistics(
            happo_factor.reshape(-1), restricted_factor.reshape(-1)
        )
        advantage_stats = compare_weighted_advantage_statistics(
            happo_factor.reshape(-1),
            restricted_factor.reshape(-1),
            agent_advantages.reshape(-1),
            active_mask=self.actor_buffer[agent_id].active_masks[:-1].reshape(-1),
        )
        clip_param = float(self.actor[agent_id].clip_param)
        surrogate_stats = compare_clipped_surrogate_statistics(
            happo_factor.reshape(-1),
            restricted_factor.reshape(-1),
            current_ratio.reshape(-1),
            agent_advantages.reshape(-1),
            clip_param=clip_param,
            active_mask=self.actor_buffer[agent_id].active_masks[:-1].reshape(-1),
        )
        peak_gpu_memory_mb = 0.0
        if self.device.type == "cuda":
            peak_gpu_memory_mb = float(torch.cuda.max_memory_allocated(self.device) / 2**20)
        return {
            "step": int(step),
            "seed": int(self.algo_args["seed"]["seed"]),
            "task": self.task_label_from_env_args(self.env_args),
            "partition": self._partition_label(),
            "agent": agent_id,
            "agent_name": self.schedule_spec.agent_names[agent_id],
            "order_strategy": self.rhappo_order_strategy,
            "order_seed": self.order_seed,
            "factor_strategy": self.factor_strategy,
            "restricted_factor_kind": (
                "ancestor"
                if self.factor_strategy == "predecessor"
                else self.factor_strategy
            ),
            "cond_set_size_happo": int(happo_cond_set_size),
            "cond_set_size_anc": int(restricted_cond_set_size),
            "cond_set_size_restricted": int(restricted_cond_set_size),
            "cond_set_size_train": int(
                happo_cond_set_size
                if self.factor_strategy == "predecessor"
                else restricted_cond_set_size
            ),
            "ratio_happo_mean": comparison["happo_mean"],
            "ratio_happo_var": comparison["happo_variance"],
            "ratio_happo_ess": comparison["happo_ess"],
            "ratio_anc_mean": comparison["ancestor_mean"],
            "ratio_anc_var": comparison["ancestor_variance"],
            "ratio_anc_ess": comparison["ancestor_ess"],
            "ratio_restricted_mean": comparison["ancestor_mean"],
            "ratio_restricted_var": comparison["ancestor_variance"],
            "ratio_restricted_ess": comparison["ancestor_ess"],
            "variance_ratio": comparison["variance_ratio"],
            "ess_ratio": comparison["ess_ratio"],
            "adv_happo_var": advantage_stats["happo_variance"],
            "adv_anc_var": advantage_stats["ancestor_variance"],
            "adv_restricted_var": advantage_stats["ancestor_variance"],
            "adv_variance_ratio": advantage_stats["variance_ratio"],
            "surrogate_sample_count": surrogate_stats["count"],
            "surrogate_happo_mean": surrogate_stats["predecessor_mean"],
            "surrogate_anc_mean": surrogate_stats["ancestor_mean"],
            "surrogate_restricted_mean": surrogate_stats["ancestor_mean"],
            "surrogate_mean_gap_anc_minus_happo": surrogate_stats["mean_gap"],
            "surrogate_mean_abs_sample_gap": surrogate_stats["mean_abs_sample_gap"],
            "surrogate_happo_var": surrogate_stats["predecessor_variance"],
            "surrogate_anc_var": surrogate_stats["ancestor_variance"],
            "surrogate_restricted_var": surrogate_stats["ancestor_variance"],
            "surrogate_variance_ratio": surrogate_stats["variance_ratio"],
            "surrogate_correlation": surrogate_stats["correlation"],
            "current_ratio_clip_fraction": surrogate_stats["clip_fraction"],
            "actor_update_seconds": float(actor_update_seconds),
            "peak_gpu_memory_mb": peak_gpu_memory_mb,
        }

    def _agent_advantage_slice(self, agent_id: int, advantages: np.ndarray) -> np.ndarray:
        if self.state_type == "EP":
            return advantages.copy().reshape(
                self.algo_args["train"]["episode_length"],
                self.algo_args["train"]["n_rollout_threads"],
                -1,
            )[..., 0]
        if self.state_type == "FP":
            return advantages[:, :, agent_id].copy()
        raise NotImplementedError(f"unsupported state_type={self.state_type}")

    def _append_variance_rows(self, rows: Iterable[dict[str, object]]) -> None:
        rows = list(rows)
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

    def _maybe_flush_variance_rows(self) -> None:
        if (
            self._total_env_steps - self._last_variance_log_step
            >= self.variance_log_interval
        ):
            self._append_variance_rows(self._latest_ratio_rows)
            self._last_variance_log_step = self._total_env_steps

    def train(self):
        actor_train_infos = []
        advantages = self._compute_advantages()
        step_increment = (
            self.algo_args["train"]["episode_length"]
            * self.algo_args["train"]["n_rollout_threads"]
        )
        current_step = self._total_env_steps + step_increment

        # Algorithm 1, line 2: initialize the dense predecessor product and
        # one restricted product per possible target agent to the identity.
        predecessor_factor = self._empty_factor()
        restricted_factors = {
            agent_id: self._empty_factor() for agent_id in range(self.num_agents)
        }
        restricted_set_kind = (
            "ancestor"
            if self.factor_strategy == "predecessor"
            else self.factor_strategy
        )
        # Forest Algorithm 1 propagates to descendants. The theorem-aligned
        # arbitrary-DAG extension instead uses Eq. (eq:dag-safe-set).
        if restricted_set_kind == "ancestor":
            propagation_targets = self.schedule_spec.descendants
        else:
            propagation_targets = self.schedule_spec.relevance_neighbors
        latest_rows: list[dict[str, object]] = []
        # Algorithm 1, line 1. Paper-facing R-HAPPO uses random_topo; the
        # remaining branches are disclosed order ablations and controls.
        if self.fixed_order or self.rhappo_order_strategy == "fixed":
            agent_order = list(self.schedule_spec.topological_order)
        elif self.rhappo_order_strategy in {"shuffle", "random_topo"}:
            agent_order = sample_topological_order(
                self.schedule_spec.adjacency,
                rng=self._order_rng,
            )
        elif self.rhappo_order_strategy == "priority_desc":
            agent_order = sample_priority_topological_order(
                self.schedule_spec.adjacency,
                self._priority_desc_scores,
                rng=self._order_rng,
            )
        elif self.rhappo_order_strategy == "priority_desc_soft":
            agent_order = sample_weighted_topological_order(
                self.schedule_spec.adjacency,
                self._priority_desc_soft_scores,
                temperature=self.rhappo_priority_temperature,
                uniform_mix=self.rhappo_priority_uniform_mix,
                rng=self._order_rng,
            )
        elif self.rhappo_order_strategy in {"full_shuffle", "random_all"}:
            agent_order = self._order_rng.sample(
                list(range(self.num_agents)),
                k=self.num_agents,
            )
        else:
            raise ValueError(
                f"unsupported rhappo_order_strategy={self.rhappo_order_strategy!r}"
            )
        happo_predecessor_sizes = {
            agent_id: order_index for order_index, agent_id in enumerate(agent_order)
        }
        order_position = {
            agent_id: order_index for order_index, agent_id in enumerate(agent_order)
        }
        restricted_predecessor_sizes = {
            agent_id: sum(
                order_position[retained_id] < order_position[agent_id]
                for retained_id in (
                    self.schedule_spec.ancestors[agent_id]
                    if restricted_set_kind == "ancestor"
                    else self.schedule_spec.relevance_neighbors[agent_id]
                )
            )
            for agent_id in agent_order
        }

        for agent_id in agent_order:
            # Algorithm 1, lines 3--4: select the accumulated target factor and
            # pass it to the otherwise unchanged HARL HAPPO actor.
            restricted_factor = restricted_factors[agent_id]
            happo_factor = predecessor_factor.copy()
            training_factor = (
                happo_factor
                if self.factor_strategy == "predecessor"
                else restricted_factor
            )
            self.actor_buffer[agent_id].update_factor(training_factor)
            agent_advantages = self._agent_advantage_slice(agent_id, advantages)

            # Save the pre-update log probabilities so Algorithm 1, line 5 can
            # measure the policy change caused by this sequential update.
            old_actions_logprob = self._evaluate_action_log_probs(agent_id)

            actor_update_started = time.perf_counter()
            if self.state_type == "EP":
                actor_train_info = self.actor[agent_id].train(
                    self.actor_buffer[agent_id], advantages.copy(), "EP"
                )
            elif self.state_type == "FP":
                actor_train_info = self.actor[agent_id].train(
                    self.actor_buffer[agent_id], advantages[:, :, agent_id].copy(), "FP"
                )
            else:
                raise NotImplementedError(f"unsupported state_type={self.state_type}")
            actor_update_seconds = time.perf_counter() - actor_update_started

            # Algorithm 1, line 5: delta_i = pi_i,new / pi_i,old on this
            # rollout. Current-agent clipping remains inside actor.train.
            new_actions_logprob = self._evaluate_action_log_probs(agent_id)
            delta = _t2n(
                getattr(torch, self.action_aggregation)(
                    torch.exp(new_actions_logprob - old_actions_logprob), dim=-1
                ).reshape(
                    self.algo_args["train"]["episode_length"],
                    self.algo_args["train"]["n_rollout_threads"],
                    1,
                )
            )

            # Experimental question Q2: compare dense and restricted factors
            # on the same rollout without changing which factor trained actor i.
            row = self._log_ratio_row(
                agent_id,
                happo_factor,
                restricted_factor,
                agent_advantages,
                current_step,
                happo_predecessor_sizes[agent_id],
                restricted_predecessor_sizes[agent_id],
                delta,
                actor_update_seconds,
            )
            latest_rows.append(row)
            actor_train_info.update(
                finite_metric_dict(
                    {
                        "ratio_happo_mean": row["ratio_happo_mean"],
                        "ratio_happo_var": row["ratio_happo_var"],
                        "ratio_anc_mean": row["ratio_anc_mean"],
                        "ratio_anc_var": row["ratio_anc_var"],
                        "ratio_anc_ess": row["ratio_anc_ess"],
                        "ratio_restricted_mean": row["ratio_restricted_mean"],
                        "ratio_restricted_var": row["ratio_restricted_var"],
                        "ratio_restricted_ess": row["ratio_restricted_ess"],
                        "ratio_variance_ratio": row["variance_ratio"],
                        "ratio_ess_ratio": row["ess_ratio"],
                        "adv_happo_var": row["adv_happo_var"],
                        "adv_anc_var": row["adv_anc_var"],
                        "adv_restricted_var": row["adv_restricted_var"],
                        "adv_variance_ratio": row["adv_variance_ratio"],
                        "cond_set_size_happo": row["cond_set_size_happo"],
                        "cond_set_size_anc": row["cond_set_size_anc"],
                        "cond_set_size_restricted": row[
                            "cond_set_size_restricted"
                        ],
                        "cond_set_size_train": row["cond_set_size_train"],
                        "surrogate_happo_mean": row["surrogate_happo_mean"],
                        "surrogate_anc_mean": row["surrogate_anc_mean"],
                        "surrogate_restricted_mean": row[
                            "surrogate_restricted_mean"
                        ],
                        "surrogate_mean_gap_anc_minus_happo": row[
                            "surrogate_mean_gap_anc_minus_happo"
                        ],
                        "surrogate_mean_abs_sample_gap": row[
                            "surrogate_mean_abs_sample_gap"
                        ],
                        "surrogate_happo_var": row["surrogate_happo_var"],
                        "surrogate_anc_var": row["surrogate_anc_var"],
                        "surrogate_restricted_var": row[
                            "surrogate_restricted_var"
                        ],
                        "surrogate_variance_ratio": row[
                            "surrogate_variance_ratio"
                        ],
                        "surrogate_correlation": row["surrogate_correlation"],
                        "current_ratio_clip_fraction": row[
                            "current_ratio_clip_fraction"
                        ],
                        "actor_update_seconds": row["actor_update_seconds"],
                        "peak_gpu_memory_mb": row["peak_gpu_memory_mb"],
                        "ratio_variance_ratio_finite": float(
                            np.isfinite(row["variance_ratio"])
                        ),
                        "ratio_ess_ratio_finite": float(np.isfinite(row["ess_ratio"])),
                        "adv_variance_ratio_finite": float(
                            np.isfinite(row["adv_variance_ratio"])
                        ),
                    }
                )
            )

            # Algorithm 1, lines 6--8 and Proposition (prop:compression):
            # update the dense product once and propagate this delta only to
            # targets whose retained set contains the current agent.
            predecessor_factor = predecessor_factor * delta
            for target_id in propagation_targets[agent_id]:
                restricted_factors[target_id] = restricted_factors[target_id] * delta

            actor_train_infos.append(actor_train_info)

        # Algorithm 1, line 9: critic, GAE, buffer, and fitting schedule remain
        # matched to HAPPO; their approximation gap is supplement Eq. (eq:gap).
        critic_train_info = self.critic.train(self.critic_buffer, self.value_normalizer)

        self._total_env_steps = current_step
        self._latest_ratio_rows = latest_rows
        self._maybe_flush_variance_rows()

        return actor_train_infos, critic_train_info

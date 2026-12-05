"""Rooted-forest restriction composed with the clip-HAPPO compatibility cell.

Paper map
---------
This runner produces the R-clip-HAPPO row in the main paper's boundary table.
It reuses Algorithm 1 (``alg:rhappo``) for legal ordering, ancestor-factor
selection, ratio recomputation, and descendant propagation, but replaces
multiplication by clip-HAPPO's running-product rule. That extra clipping is
outside Theorem (``thm:rb``), so this is a disclosed compatibility test rather
than another exactness claim.
"""

from __future__ import annotations

import numpy as np
import time

from rhappo.integrations.harl.bootstrap import ensure_harl_on_path
from rhappo.integrations.harl.clip_happo_runner import (
    clip_factor_product,
    compute_happo_ratio_delta,
)
from rhappo.integrations.harl.rhappo_runner import RHAPPOHARunner
from rhappo.utils.dag_utils import sample_topological_order
from rhappo.utils.metrics import finite_metric_dict

ensure_harl_on_path()

from harl.algorithms.actors import ALGO_REGISTRY


ALGO_REGISTRY.setdefault("r_clip_happo", ALGO_REGISTRY["happo"])


class RClipHAPPOHARunner(RHAPPOHARunner):
    """R-HAPPO-style ancestor conditioning with clip-HAPPO running products."""

    def train(self):
        actor_train_infos = []
        advantages = self._compute_advantages()
        step_increment = (
            self.algo_args["train"]["episode_length"]
            * self.algo_args["train"]["n_rollout_threads"]
        )
        current_step = self._total_env_steps + step_increment

        # Algorithm 1, line 2: dense and ancestor products start at one.
        predecessor_factor = self._empty_factor()
        ancestor_factors = {
            agent_id: self._empty_factor() for agent_id in range(self.num_agents)
        }
        latest_rows: list[dict[str, object]] = []
        # Algorithm 1, line 1: use a legal forest order in the restricted arm.
        agent_order = (
            list(self.schedule_spec.topological_order)
            if self.fixed_order
            else sample_topological_order(self.schedule_spec.adjacency, rng=self._order_rng)
        )
        happo_predecessor_sizes = {
            agent_id: order_index for order_index, agent_id in enumerate(agent_order)
        }

        for agent_id in agent_order:
            # Algorithm 1, lines 3--4: train on this target's ancestor factor.
            ancestor_factor = ancestor_factors[agent_id]
            clipped_predecessor_factor = predecessor_factor.copy()
            self.actor_buffer[agent_id].update_factor(ancestor_factor)
            agent_advantages = self._agent_advantage_slice(agent_id, advantages)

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

            new_actions_logprob = self._evaluate_action_log_probs(agent_id)
            # Algorithm 1, line 5: recompute the updated agent's ratio delta.
            delta = compute_happo_ratio_delta(
                action_aggregation=self.action_aggregation,
                new_actions_logprob=new_actions_logprob,
                old_actions_logprob=old_actions_logprob,
                episode_length=self.algo_args["train"]["episode_length"],
                n_rollout_threads=self.algo_args["train"]["n_rollout_threads"],
            )

            row = self._log_ratio_row(
                agent_id,
                clipped_predecessor_factor,
                ancestor_factor,
                agent_advantages,
                current_step,
                happo_predecessor_sizes[agent_id],
                len(self.schedule_spec.ancestors[agent_id]),
                delta,
                actor_update_seconds,
            )
            row["baseline_algo"] = "clip_happo"
            latest_rows.append(row)
            actor_train_info.update(
                finite_metric_dict(
                    {
                        "ratio_happo_mean": row["ratio_happo_mean"],
                        "ratio_happo_var": row["ratio_happo_var"],
                        "ratio_anc_mean": row["ratio_anc_mean"],
                        "ratio_anc_var": row["ratio_anc_var"],
                        "ratio_anc_ess": row["ratio_anc_ess"],
                        "ratio_variance_ratio": row["variance_ratio"],
                        "ratio_ess_ratio": row["ess_ratio"],
                        "adv_happo_var": row["adv_happo_var"],
                        "adv_anc_var": row["adv_anc_var"],
                        "adv_variance_ratio": row["adv_variance_ratio"],
                        "cond_set_size_happo": row["cond_set_size_happo"],
                        "cond_set_size_anc": row["cond_set_size_anc"],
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

            # Algorithm 1, lines 6--8 with the compatibility modification:
            # dense and descendant products both use clip-HAPPO's running clip.
            predecessor_factor = clip_factor_product(predecessor_factor, delta)
            for descendant_id in self.schedule_spec.descendants[agent_id]:
                ancestor_factors[descendant_id] = clip_factor_product(
                    ancestor_factors[descendant_id], delta
                )

            actor_train_infos.append(actor_train_info)

        critic_train_info = self.critic.train(self.critic_buffer, self.value_normalizer)

        self._total_env_steps = current_step
        self._latest_ratio_rows = latest_rows
        self._maybe_flush_variance_rows()

        return actor_train_infos, critic_train_info

"""Clip-HAPPO runner implemented as a thin HARL overlay."""

from __future__ import annotations

import numpy as np
import torch

from rhappo.integrations.harl.bootstrap import ensure_harl_on_path

ensure_harl_on_path()

from harl.algorithms.actors import ALGO_REGISTRY
from harl.runners.on_policy_ha_runner import OnPolicyHARunner
from harl.utils.trans_tools import _t2n


ALGO_REGISTRY.setdefault("clip_happo", ALGO_REGISTRY["happo"])


def compute_happo_ratio_delta(
    *,
    action_aggregation: str,
    new_actions_logprob,
    old_actions_logprob,
    episode_length: int,
    n_rollout_threads: int,
) -> np.ndarray:
    """Aggregate the updated agent's importance ratio into HARL's factor shape."""

    return _t2n(
        getattr(torch, action_aggregation)(
            torch.exp(new_actions_logprob - old_actions_logprob), dim=-1
        ).reshape(episode_length, n_rollout_threads, 1)
    )


def clip_factor_product(factor: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Apply the running predecessor-product clip used by clip-HAPPO."""

    return np.minimum(factor * delta, 1.0).astype(np.float32, copy=False)


class ClipHAPPOHARunner(OnPolicyHARunner):
    """HARL HAPPO runner with a clipped running predecessor product."""

    def train(self):
        actor_train_infos = []

        factor = np.ones(
            (
                self.algo_args["train"]["episode_length"],
                self.algo_args["train"]["n_rollout_threads"],
                1,
            ),
            dtype=np.float32,
        )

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

        if self.fixed_order:
            agent_order = list(range(self.num_agents))
        else:
            agent_order = list(torch.randperm(self.num_agents).numpy())

        for agent_id in agent_order:
            self.actor_buffer[agent_id].update_factor(factor)

            available_actions = (
                None
                if self.actor_buffer[agent_id].available_actions is None
                else self.actor_buffer[agent_id]
                .available_actions[:-1]
                .reshape(-1, *self.actor_buffer[agent_id].available_actions.shape[2:])
            )

            old_actions_logprob, _, _ = self.actor[agent_id].evaluate_actions(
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

            new_actions_logprob, _, _ = self.actor[agent_id].evaluate_actions(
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

            delta = compute_happo_ratio_delta(
                action_aggregation=self.action_aggregation,
                new_actions_logprob=new_actions_logprob,
                old_actions_logprob=old_actions_logprob,
                episode_length=self.algo_args["train"]["episode_length"],
                n_rollout_threads=self.algo_args["train"]["n_rollout_threads"],
            )
            factor = clip_factor_product(factor, delta)
            actor_train_infos.append(actor_train_info)

        critic_train_info = self.critic.train(self.critic_buffer, self.value_normalizer)
        return actor_train_infos, critic_train_info

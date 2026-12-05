"""Gymnasium/MuJoCo compatibility for HARL's legacy MA-MuJoCo wrapper."""

from __future__ import annotations

from functools import partial
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box

from rhappo.integrations.harl.bootstrap import ensure_harl_on_path
from rhappo.envs.identity import SCENARIO_VERSION_MAP

ensure_harl_on_path()

from harl.envs.mamujoco.multiagent_mujoco.multiagentenv import MultiAgentEnv
from harl.envs.mamujoco.multiagent_mujoco.obsk import (
    build_obs,
    get_joints_at_kdist,
    get_parts_and_edges,
)


def _normalized_box(dim: int) -> Box:
    return Box(
        low=-np.ones(dim, dtype=np.float32),
        high=np.ones(dim, dtype=np.float32),
        dtype=np.float32,
    )


def validate_action_groups(
    *,
    base_labels: Sequence[str],
    action_groups: Sequence[Sequence[str]],
) -> tuple[tuple[int, ...], ...]:
    """Resolve named action groups to index groups with strict coverage checks."""

    if not action_groups:
        raise ValueError("rhappo_action_groups cannot be empty")
    label_to_index = {label: index for index, label in enumerate(base_labels)}
    index_groups: list[tuple[int, ...]] = []
    used_indices: list[int] = []
    for group in action_groups:
        if not group:
            raise ValueError("action group cannot be empty")
        group_indices: list[int] = []
        for label in group:
            if label not in label_to_index:
                known = ", ".join(base_labels)
                raise ValueError(
                    f"unknown actuator label {label!r}; known labels: [{known}]"
                )
            group_indices.append(label_to_index[label])
        index_groups.append(tuple(group_indices))
        used_indices.extend(group_indices)

    if len(set(used_indices)) != len(used_indices):
        raise ValueError("rhappo_action_groups contains duplicate actuator labels")
    expected = list(range(len(base_labels)))
    if sorted(used_indices) != expected:
        missing = sorted(set(expected) - set(used_indices))
        raise ValueError(
            "rhappo_action_groups must cover each actuator exactly once; "
            f"missing indices={missing}"
        )
    return tuple(index_groups)


def scatter_group_actions(
    *,
    actions: Sequence[np.ndarray],
    action_group_indices: Sequence[Sequence[int]],
    base_action_dim: int,
) -> np.ndarray:
    """Scatter grouped per-agent actions into the base MuJoCo action vector."""

    flat_actions = np.zeros(base_action_dim, dtype=np.float32)
    for agent_id, indices in enumerate(action_group_indices):
        group_dim = len(indices)
        if group_dim == 0:
            continue
        agent_action = np.asarray(actions[agent_id], dtype=np.float32).reshape(-1)
        if agent_action.shape[0] < group_dim:
            raise ValueError(
                f"agent {agent_id} action dim {agent_action.shape[0]} < group dim {group_dim}"
            )
        values = agent_action[:group_dim]
        flat_actions[np.asarray(indices, dtype=np.int64)] = values
    return flat_actions


class NormalizedActions(gym.ActionWrapper):
    def action(self, action):
        scaled = (action + 1) / 2
        scaled *= self.action_space.high - self.action_space.low
        scaled += self.action_space.low
        return scaled

    def reverse_action(self, action):
        action = action - self.action_space.low
        action = action / (self.action_space.high - self.action_space.low)
        return action * 2 - 1


class CompatMujocoMulti(MultiAgentEnv):
    """Drop-in replacement for HARL MujocoMulti using Gymnasium v5 envs."""

    def __init__(self, batch_size=None, **kwargs):
        super().__init__(batch_size, **kwargs)
        self.scenario = kwargs["env_args"]["scenario"]
        self.agent_conf = kwargs["env_args"]["agent_conf"]
        self.partition = kwargs["env_args"].get("rhappo_partition", "default")
        self.gymnasium_scenario = kwargs["env_args"].get(
            "gymnasium_scenario", SCENARIO_VERSION_MAP.get(self.scenario, self.scenario)
        )
        self.latent_torso_dim = int(kwargs["env_args"].get("rhappo_latent_torso_dim", 0))
        self.use_latent_torso = bool(kwargs["env_args"].get("rhappo_latent_torso", False))
        self.use_latent_torso = (
            self.use_latent_torso
            and self.scenario == "Ant-v2"
            and self.partition == "b"
        )
        if self.use_latent_torso and self.latent_torso_dim != 1:
            raise ValueError(
                "R-HAPPO latent torso currently requires rhappo_latent_torso_dim == 1"
            )

        (
            self.physical_agent_partitions,
            self.mujoco_edges,
            self.mujoco_globals,
        ) = get_parts_and_edges(self.scenario, self.agent_conf)

        custom_action_groups = kwargs["env_args"].get("rhappo_action_groups")
        self.use_custom_action_groups = bool(custom_action_groups)
        if self.use_latent_torso and self.use_custom_action_groups:
            raise ValueError(
                "rhappo_latent_torso and rhappo_action_groups are mutually exclusive"
            )

        self.action_group_indices: list[tuple[int, ...]] = []
        self.action_group_labels: list[tuple[str, ...]] = []
        if self.use_latent_torso:
            self.agent_partitions = [tuple()] + list(self.physical_agent_partitions)
            offset = 0
            self.action_group_indices.append(tuple())
            self.action_group_labels.append(tuple())
            for partition in self.physical_agent_partitions:
                group_len = len(partition)
                self.action_group_indices.append(tuple(range(offset, offset + group_len)))
                self.action_group_labels.append(
                    tuple(getattr(node, "label", f"act_{offset + idx}") for idx, node in enumerate(partition))
                )
                offset += group_len
        elif self.use_custom_action_groups:
            if self.agent_conf != "17x1":
                raise ValueError(
                    "rhappo_action_groups currently supports only Humanoid 17x1 setups"
                )
            if self.scenario not in {"Humanoid-v2", "Humanoid-v5"}:
                raise ValueError(
                    "rhappo_action_groups is only supported for Humanoid-v2/Humanoid-v5"
                )
            if any(len(partition) != 1 for partition in self.physical_agent_partitions):
                raise ValueError(
                    "Humanoid custom grouping expects 17x1 physical partitions (single actuator per partition)"
                )
            base_nodes = [partition[0] for partition in self.physical_agent_partitions]
            base_labels = [node.label for node in base_nodes]
            index_groups = validate_action_groups(
                base_labels=base_labels,
                action_groups=custom_action_groups,
            )
            self.agent_partitions = [
                tuple(base_nodes[index] for index in group_indices)
                for group_indices in index_groups
            ]
            self.action_group_indices = [tuple(group_indices) for group_indices in index_groups]
            self.action_group_labels = [
                tuple(base_labels[index] for index in group_indices)
                for group_indices in index_groups
            ]
        else:
            self.agent_partitions = list(self.physical_agent_partitions)
            offset = 0
            for partition in self.agent_partitions:
                group_len = len(partition)
                self.action_group_indices.append(tuple(range(offset, offset + group_len)))
                self.action_group_labels.append(
                    tuple(getattr(node, "label", f"act_{offset + idx}") for idx, node in enumerate(partition))
                )
                offset += group_len

        self.n_agents = len(self.agent_partitions)
        self.n_actions = max(len(partition) for partition in self.agent_partitions)
        self.obs_add_global_pos = kwargs["env_args"].get("obs_add_global_pos", False)
        self.agent_obsk = kwargs["env_args"].get("agent_obsk", None)
        self.agent_obsk_agents = kwargs["env_args"].get("agent_obsk_agents", False)

        if self.agent_obsk is not None:
            self.k_categories_label = kwargs["env_args"].get("k_categories")
            if self.k_categories_label is None:
                if self.scenario in ["Ant-v2", "manyagent_ant"]:
                    self.k_categories_label = "qpos,qvel,cfrc_ext|qpos"
                elif self.scenario in ["Humanoid-v2", "Humanoid-v5", "HumanoidStandup-v2"]:
                    self.k_categories_label = (
                        "qpos,qvel,cfrc_ext,cvel,cinert,qfrc_actuator|qpos"
                    )
                elif self.scenario in ["Reacher-v2"]:
                    self.k_categories_label = "qpos,qvel,fingertip_dist|qpos"
                elif self.scenario in ["coupled_half_cheetah"]:
                    self.k_categories_label = "qpos,qvel,ten_J,ten_length,ten_velocity|"
                else:
                    self.k_categories_label = "qpos,qvel|qpos"

            k_split = self.k_categories_label.split("|")
            self.k_categories = [
                k_split[k if k < len(k_split) else -1].split(",")
                for k in range(self.agent_obsk + 1)
            ]
            global_label = kwargs["env_args"].get("global_categories")
            self.global_categories = global_label.split(",") if global_label else []
            if self.use_latent_torso:
                self.k_dicts = []
            else:
                self.k_dicts = [
                    get_joints_at_kdist(
                        agent_id,
                        self.agent_partitions,
                        self.mujoco_edges,
                        k=self.agent_obsk,
                        kagents=False,
                    )
                    for agent_id in range(self.n_agents)
                ]

        self.episode_limit = self.args.episode_limit
        self.wrapped_env = NormalizedActions(
            gym.make(self.gymnasium_scenario, max_episode_steps=self.episode_limit)
        )
        self.env = self.wrapped_env.unwrapped
        self.steps = 0
        self._last_reset_info: dict[str, Any] = {}
        self._last_torso_latent = np.zeros(self.latent_torso_dim, dtype=np.float32)
        self.reset()

        self.obs_size = self.get_obs_size()
        self.share_obs_size = self.get_state_size()
        self.n = self.n_agents
        self.observation_space = [
            Box(low=-10, high=10, shape=(self.obs_size,), dtype=np.float32)
            for _ in range(self.n_agents)
        ]
        self.share_observation_space = [
            Box(low=-10, high=10, shape=(self.share_obs_size,), dtype=np.float32)
            for _ in range(self.n_agents)
        ]

        if self.use_latent_torso:
            self.true_action_space = tuple(_normalized_box(1) for _ in range(self.n_agents))
            self.action_space = tuple(_normalized_box(1) for _ in range(self.n_agents))
        elif self.use_custom_action_groups:
            base_low = np.asarray(self.env.action_space.low, dtype=np.float32)
            base_high = np.asarray(self.env.action_space.high, dtype=np.float32)
            self.true_action_space = tuple(
                Box(
                    low=base_low[np.asarray(indices, dtype=np.int64)],
                    high=base_high[np.asarray(indices, dtype=np.int64)],
                    dtype=np.float32,
                )
                for indices in self.action_group_indices
            )
            max_dim = max(space.shape[0] for space in self.true_action_space)
            self.action_space = tuple(
                Box(
                    low=-np.ones(max_dim, dtype=np.float32),
                    high=np.ones(max_dim, dtype=np.float32),
                    dtype=np.float32,
                )
                for _ in range(self.n_agents)
            )
        else:
            action_dims = [len(partition) for partition in self.agent_partitions]
            self.true_action_space = tuple(
                Box(
                    self.env.action_space.low[
                        sum(action_dims[:agent_id]) : sum(action_dims[: agent_id + 1])
                    ],
                    self.env.action_space.high[
                        sum(action_dims[:agent_id]) : sum(action_dims[: agent_id + 1])
                    ],
                    dtype=np.float32,
                )
                for agent_id in range(self.n_agents)
            )
            max_dim = max(space.shape[0] for space in self.true_action_space)
            self.action_space = tuple(
                Box(
                    low=-np.ones(max_dim, dtype=np.float32),
                    high=np.ones(max_dim, dtype=np.float32),
                    dtype=np.float32,
                )
                for _ in range(self.n_agents)
            )

    def _get_base_obs(self):
        return self.env._get_obs()

    def _latent_features(self) -> np.ndarray:
        if not self.use_latent_torso:
            return np.empty(0, dtype=np.float32)
        return np.asarray(self._last_torso_latent, dtype=np.float32).reshape(-1)

    def _augment_obs(self, state: np.ndarray, agent_id: int) -> np.ndarray:
        agent_id_feats = np.zeros(self.n_agents, dtype=np.float32)
        agent_id_feats[agent_id] = 1.0
        if self.use_latent_torso:
            return np.concatenate(
                [_safe_standardize(state), agent_id_feats, self._latent_features()]
            ).astype(np.float32)
        return _safe_standardize(
            np.concatenate([state, agent_id_feats, self._latent_features()])
        )

    def _augment_state(self, state: np.ndarray) -> np.ndarray:
        if self.use_latent_torso:
            return np.concatenate(
                [_safe_standardize(state), self._latent_features()]
            ).astype(np.float32)
        return _safe_standardize(np.concatenate([state, self._latent_features()]))

    def step(self, actions):
        if self.use_latent_torso:
            torso_latent = np.clip(
                np.asarray(actions[0][: self.latent_torso_dim], dtype=np.float32),
                -1.0,
                1.0,
            )
            flat_actions = np.concatenate(
                [
                    actions[i + 1][: self.true_action_space[i + 1].low.shape[0]]
                    for i in range(self.n_agents - 1)
                ]
            )
        elif self.use_custom_action_groups:
            flat_actions = scatter_group_actions(
                actions=actions,
                action_group_indices=self.action_group_indices,
                base_action_dim=int(self.env.action_space.shape[0]),
            )
        else:
            flat_actions = np.concatenate(
                [
                    actions[i][: self.true_action_space[i].low.shape[0]]
                    for i in range(self.n_agents)
                ]
            )
        _, reward, terminated, truncated, info = self.wrapped_env.step(flat_actions)
        done = bool(terminated or truncated)
        self.steps += 1
        info = dict(info)
        if done:
            info["bad_transition"] = bool(truncated and not terminated)
        if self.use_latent_torso:
            self._last_torso_latent = torso_latent.copy()

        rewards = [[reward]] * self.n_agents
        dones = [done] * self.n_agents
        infos = [info for _ in range(self.n_agents)]
        return (
            self.get_obs(),
            self.get_state(),
            rewards,
            dones,
            infos,
            self.get_avail_actions(),
        )

    def get_obs(self):
        state = self._get_base_obs()
        obs_n = []
        for agent_id in range(self.n_agents):
            obs_n.append(self._augment_obs(state, agent_id))
        return obs_n

    def get_obs_agent(self, agent_id):
        if self.agent_obsk is None or self.use_latent_torso:
            return self._get_base_obs()
        return build_obs(
            self.env,
            self.k_dicts[agent_id],
            self.k_categories,
            self.mujoco_globals,
            self.global_categories,
        )

    def get_obs_size(self):
        return len(self.get_obs()[0])

    def get_state(self, team=None):
        state = self._augment_state(self._get_base_obs())
        return [state for _ in range(self.n_agents)]

    def get_state_size(self):
        return len(self.get_state()[0])

    def get_avail_actions(self):
        return None

    def get_avail_agent_actions(self, agent_id):
        return None

    def get_total_actions(self):
        return self.n_actions

    def get_stats(self):
        return {}

    def get_agg_stats(self, stats):
        return {}

    def reset(self, **kwargs):
        self.steps = 0
        if self.use_latent_torso:
            self._last_torso_latent = np.zeros(self.latent_torso_dim, dtype=np.float32)
        seed = kwargs.pop("seed", None)
        _, info = self.wrapped_env.reset(seed=seed, **kwargs)
        self._last_reset_info = dict(info)
        return self.get_obs(), self.get_state(), self.get_avail_actions()

    def render(self, **kwargs):
        return self.wrapped_env.render(**kwargs)

    def close(self):
        self.wrapped_env.close()

    def seed(self, seed):
        self.reset(seed=seed)

    def get_env_info(self):
        return {
            "state_shape": self.get_state_size(),
            "obs_shape": self.get_obs_size(),
            "n_actions": self.get_total_actions(),
            "n_agents": self.n_agents,
            "episode_limit": self.episode_limit,
            "action_spaces": self.action_space,
            "actions_dtype": np.float32,
            "normalise_actions": False,
        }


def _safe_standardize(values):
    values = np.asarray(values, dtype=np.float32)
    std = float(np.std(values))
    if std < 1e-8:
        return values - float(np.mean(values))
    return (values - float(np.mean(values))) / std


def install_mamujoco_compat() -> None:
    """Patch HARL to use the Gymnasium-backed MAMuJoCo implementation."""

    import harl.envs.mamujoco.multiagent_mujoco.mujoco_multi as mujoco_multi

    mujoco_multi.MujocoMulti = CompatMujocoMulti

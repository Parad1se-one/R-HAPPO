"""Short-horizon parent-local rooted-forest environment."""

from __future__ import annotations

import copy
from typing import Sequence

import gym
import numpy as np


TREE7_PARENTS = (-1, 0, 0, 1, 1, 2, 2)
FOREST2X7_PARENTS = (-1, 0, 0, 1, 1, 2, 2, -1, 7, 7, 8, 8, 9, 9)
GRAPH_PARENTS = {
    "tree7": TREE7_PARENTS,
    "forest2x7": FOREST2X7_PARENTS,
}


def ancestor_sets(parents: Sequence[int]) -> tuple[frozenset[int], ...]:
    """Return strict ancestor sets for a valid parent array."""
    closures: list[frozenset[int]] = []
    for node, parent in enumerate(parents):
        ancestors: set[int] = set()
        while parent >= 0:
            if parent >= node or parent in ancestors:
                raise ValueError("parents must define an acyclic topological parent array")
            ancestors.add(parent)
            parent = int(parents[parent])
        closures.append(frozenset(ancestors))
    return tuple(closures)


class RootedForestToyEnv:
    """HARL-compatible rooted-forest task with exact parent-local factors."""

    def __init__(self, env_args: dict[str, object] | None = None):
        args = copy.deepcopy(env_args or {})
        graph_type = str(args.get("graph_type", "tree7")).lower()
        if graph_type not in GRAPH_PARENTS:
            raise ValueError(
                f"unsupported graph_type={graph_type!r}; expected one of {sorted(GRAPH_PARENTS)}"
            )

        self.graph_type = graph_type
        self.parents = GRAPH_PARENTS[graph_type]
        self.n_agents = len(self.parents)
        self.horizon = int(args.get("horizon", 4))
        self.noise_eta = float(args.get("noise_eta", 0.03))
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if not 0.0 <= self.noise_eta <= 1.0:
            raise ValueError("noise_eta must be in [0, 1]")

        self.ancestor_sets = ancestor_sets(self.parents)
        self.topo_order = tuple(range(self.n_agents))
        self.depths = tuple(len(ancestors) for ancestors in self.ancestor_sets)
        self.children = tuple(
            tuple(node for node, parent in enumerate(self.parents) if parent == agent)
            for agent in range(self.n_agents)
        )

        obs_dim = self.n_agents + 1
        self.observation_space = [
            gym.spaces.Box(-1.0, 1.0, shape=(obs_dim,), dtype=np.float32)
            for _ in range(self.n_agents)
        ]
        self.share_observation_space = [
            gym.spaces.Box(0.0, 1.0, shape=(obs_dim,), dtype=np.float32)
            for _ in range(self.n_agents)
        ]
        self.action_space = [gym.spaces.Discrete(2) for _ in range(self.n_agents)]
        self._rng = np.random.RandomState()
        self._state = np.zeros(self.n_agents, dtype=np.int8)
        self._time = 0

    def seed(self, seed: int) -> None:
        self._rng = np.random.RandomState(int(seed))
        for agent, space in enumerate(self.action_space):
            space.seed(int(seed) + agent + 1)

    def reset(self):
        self._state = self._rng.binomial(1, 0.5, size=self.n_agents).astype(np.int8)
        self._time = 0
        return self.get_obs(), self.get_share_obs(), self.get_avail_actions()

    def step(self, actions):
        action_bits = np.asarray(actions, dtype=np.int64).reshape(self.n_agents)
        if np.any((action_bits < 0) | (action_bits > 1)):
            raise ValueError("all actions must be binary")

        state = self._state.copy()
        local_rewards = np.zeros(self.n_agents, dtype=np.float32)
        next_state = np.zeros(self.n_agents, dtype=np.int8)
        noise = self._rng.binomial(1, self.noise_eta, size=self.n_agents).astype(np.int8)

        for agent, parent in enumerate(self.parents):
            if parent < 0:
                target = state[agent]
                transition_bit = state[agent] ^ action_bits[agent]
            else:
                target = state[agent] ^ action_bits[parent]
                transition_bit = (
                    state[agent]
                    ^ action_bits[agent]
                    ^ state[parent]
                    ^ action_bits[parent]
                )
            local_rewards[agent] = float(action_bits[agent] == target)
            next_state[agent] = transition_bit ^ noise[agent]

        self._state = next_state
        self._time += 1
        done = self._time >= self.horizon
        team_reward = float(np.mean(local_rewards))
        payload = {
            "local_rewards": local_rewards.tolist(),
            "state_bits": state.tolist(),
            "next_state_bits": next_state.tolist(),
            "depths": list(self.depths),
            "parents": list(self.parents),
        }
        infos = [
            {**payload, "agent_id": agent, "local_reward": float(local_rewards[agent])}
            for agent in range(self.n_agents)
        ]
        rewards = np.full((self.n_agents, 1), team_reward, dtype=np.float32)
        dones = np.full(self.n_agents, done, dtype=np.bool_)
        return (
            self.get_obs(),
            self.get_share_obs(),
            rewards,
            dones,
            infos,
            self.get_avail_actions(),
        )

    def get_state(self) -> np.ndarray:
        return self._state.astype(np.float32, copy=True)

    def get_obs(self) -> np.ndarray:
        time_value = np.float32(self._time / self.horizon)
        observations = np.full(
            (self.n_agents, self.n_agents + 1), -1.0, dtype=np.float32
        )
        observations[:, 0] = time_value
        for agent, ancestors in enumerate(self.ancestor_sets):
            visible = (*sorted(ancestors), agent)
            observations[agent, np.asarray(visible, dtype=np.int64) + 1] = self._state[
                list(visible)
            ]
        return observations

    def get_share_obs(self) -> np.ndarray:
        state = np.concatenate(
            ([np.float32(self._time / self.horizon)], self._state.astype(np.float32))
        )
        return np.repeat(state[None, :], self.n_agents, axis=0)

    def get_avail_actions(self) -> np.ndarray:
        return np.ones((self.n_agents, 2), dtype=np.float32)

    def get_env_info(self) -> dict[str, object]:
        return {
            "n_agents": self.n_agents,
            "episode_limit": self.horizon,
            "parents": list(self.parents),
            "topo_order": list(self.topo_order),
            "ancestor_sets": [sorted(values) for values in self.ancestor_sets],
            "depths": list(self.depths),
        }

    def close(self) -> None:
        return None

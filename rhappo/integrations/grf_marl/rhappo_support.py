"""Shared R-HAPPO helpers for the vendored GRF_MARL backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rhappo.utils.dag_utils import RootedForestSpec, load_rooted_forest_spec, sample_topological_order


def load_rhappo_schedule(
    dag_path: str | Path,
    *,
    expected_num_agents: int,
) -> RootedForestSpec:
    schedule = load_rooted_forest_spec(dag_path)
    if schedule.num_agents != int(expected_num_agents):
        raise ValueError(
            f"R-HAPPO DAG num_agents={schedule.num_agents} does not match "
            f"expected_num_agents={expected_num_agents}"
        )
    return schedule


def validate_fixed_agent_order(
    order: list[int] | tuple[int, ...] | np.ndarray,
    *,
    num_agents: int,
) -> np.ndarray:
    resolved = np.asarray(order, dtype=np.int64)
    if resolved.ndim != 1 or len(resolved) != int(num_agents):
        raise ValueError(
            f"fixed_agent_order must have shape ({num_agents},), got {resolved.shape!r}"
        )
    if sorted(int(agent_id) for agent_id in resolved.tolist()) != list(range(int(num_agents))):
        raise ValueError(
            f"fixed_agent_order must be a permutation of 0..{int(num_agents) - 1}"
        )
    return resolved


def build_agent_sequence(
    order: np.ndarray,
    *,
    use_agent_block: bool,
    block_num: int | None,
    use_cum_sequence: bool,
) -> list[np.ndarray]:
    if use_agent_block:
        if block_num is None or int(block_num) <= 0:
            raise ValueError(f"block_num must be positive when use_agent_block=True, got {block_num!r}")
        blocks = [block for block in np.array_split(order, int(block_num)) if len(block) > 0]
    else:
        blocks = [np.asarray([int(agent_id)], dtype=np.int64) for agent_id in order.tolist()]

    if not use_cum_sequence:
        return [np.asarray(block, dtype=np.int64) for block in blocks]

    cumulative: list[np.ndarray] = []
    prefix: list[np.ndarray] = []
    for block in blocks:
        prefix.append(np.asarray(block, dtype=np.int64))
        cumulative.append(np.concatenate(prefix))
    return cumulative


def sample_rhappo_order(
    schedule: RootedForestSpec,
    *,
    update_order: str,
) -> np.ndarray:
    if update_order == "fixed":
        return np.asarray(schedule.topological_order, dtype=np.int64)
    if update_order == "shuffle":
        return np.asarray(sample_topological_order(schedule.adjacency), dtype=np.int64)
    raise ValueError(f"unsupported R-HAPPO update_order={update_order!r}")


def build_rhappo_other_agent_prod_imp_weights(
    each_agent_imp_weights: torch.Tensor,
    *,
    schedule: RootedForestSpec,
    agent_ids: np.ndarray | None,
) -> torch.Tensor:
    if each_agent_imp_weights.ndim != 3:
        raise ValueError(
            f"expected each_agent_imp_weights with shape [batch, num_agents, 1], "
            f"got {tuple(each_agent_imp_weights.shape)!r}"
        )

    num_agents = int(schedule.num_agents)
    if int(each_agent_imp_weights.shape[1]) != num_agents:
        raise ValueError(
            f"importance-weight tensor num_agents={each_agent_imp_weights.shape[1]} "
            f"does not match schedule.num_agents={num_agents}"
        )

    selected = (
        np.asarray(agent_ids, dtype=np.int64)
        if agent_ids is not None
        else np.arange(num_agents, dtype=np.int64)
    )
    repeats = len(selected)
    dependency_mask = torch.zeros(
        (repeats, num_agents, 1),
        dtype=torch.bool,
        device=each_agent_imp_weights.device,
    )
    for row_index, agent_id in enumerate(selected.tolist()):
        for ancestor_id in schedule.ancestors[int(agent_id)]:
            dependency_mask[row_index, int(ancestor_id), 0] = True

    expanded = each_agent_imp_weights.unsqueeze(1).repeat_interleave(repeats, dim=1)
    expanded = expanded.masked_fill(~dependency_mask.unsqueeze(0), 1.0)
    return expanded.prod(dim=2).reshape(-1, 1)

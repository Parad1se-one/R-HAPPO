"""User-facing helpers for R-HAPPO.

Paper map
---------
``compute_factor_trajectories`` is the array-level form of Algorithm 1 in the
main paper (``alg:rhappo``). The three returned trajectories correspond to the
full predecessor product, the rooted-forest ancestor product, and the
arbitrary-DAG safe product in Eq. (``eq:dag-safe-set``). Descendant
propagation and its factor-occurrence count are Proposition (``prop:compression``).
PPO current-agent clipping remains in the actor; its practical-gradient
boundary is supplement Eq. (``eq:gap``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from rhappo.utils.dag_utils import RootedForestSpec, load_rooted_forest_spec


@dataclass(frozen=True)
class RHAPPOConfig:
    """Configuration payload for the R-HAPPO HARL runner."""

    dag_path: Path | str
    variance_log_interval: int = 10_000
    variance_output_path: Path | str | None = None

    def load_spec(self) -> RootedForestSpec:
        return load_rooted_forest_spec(self.dag_path)

    def to_runner_kwargs(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "dag_path": str(self.dag_path),
            "variance_log_interval": int(self.variance_log_interval),
        }
        if self.variance_output_path is not None:
            payload["variance_output_path"] = str(self.variance_output_path)
        return payload


def build_rhappo_run_kwargs(
    dag_path: Path | str,
    variance_log_interval: int = 10_000,
    variance_output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build kwargs for `RHAPPOHARunner`."""

    return RHAPPOConfig(
        dag_path=dag_path,
        variance_log_interval=variance_log_interval,
        variance_output_path=variance_output_path,
    ).to_runner_kwargs()


def compute_factor_trajectories(
    spec: RootedForestSpec,
    ratio_deltas: Mapping[int, Iterable[float] | np.ndarray],
) -> dict[int, dict[str, np.ndarray]]:
    """Compute the three factor paths compared in the paper.

    Each input vector is the post-update new-to-old ratio for one agent.
    Algorithm 1 requires the product accumulated before the target is updated:
    all earlier ratios for HAPPO, ancestor ratios for the forest method, or
    downstream-relevance ratios for Eq. (``eq:dag-safe-set``).
    """

    normalized = {
        agent_id: np.asarray(list(values), dtype=np.float64).reshape(-1)
        for agent_id, values in ratio_deltas.items()
    }
    if set(normalized) != set(range(spec.num_agents)):
        raise ValueError("ratio_deltas must provide one vector per agent id")

    vector_length = {value.shape[0] for value in normalized.values()}
    if len(vector_length) != 1:
        raise ValueError("all ratio vectors must share the same length")

    base = np.ones(next(iter(vector_length)), dtype=np.float64)
    predecessor_factor = base.copy()
    ancestor_factors = {agent_id: base.copy() for agent_id in range(spec.num_agents)}
    dag_safe_factors = {agent_id: base.copy() for agent_id in range(spec.num_agents)}
    trajectories: dict[int, dict[str, np.ndarray]] = {}

    for agent_id in spec.topological_order:
        # Algorithm 1, lines 3--4: read the factor accumulated before updating
        # this agent. Roots therefore receive the multiplicative identity.
        trajectories[agent_id] = {
            "happo": predecessor_factor.copy(),
            "ancestor": ancestor_factors[agent_id].copy(),
            "dag_safe": dag_safe_factors[agent_id].copy(),
        }
        # Algorithm 1, line 5: the current agent's new-to-old ratio delta.
        delta = normalized[agent_id]
        predecessor_factor = predecessor_factor * delta
        # Algorithm 1, lines 6--8 and Proposition (prop:compression): in a
        # forest, a delta is retained precisely by the agent's descendants.
        for descendant_id in spec.descendants[agent_id]:
            ancestor_factors[descendant_id] = ancestor_factors[descendant_id] * delta
        # Supplement "Arbitrary-DAG safe conditioning": a general DAG uses
        # downstream-relevance neighbors rather than descendants.
        for relevant_id in spec.relevance_neighbors[agent_id]:
            dag_safe_factors[relevant_id] = dag_safe_factors[relevant_id] * delta

    return trajectories

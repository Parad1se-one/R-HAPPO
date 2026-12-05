"""Dependency-DAG helpers for R-HAPPO schedules and ratio sets.

Paper map
---------
The validators implement the main paper's "Graph specification" contract.
``sample_topological_order`` is Algorithm 1, line 1 (randomized Kahn sorting).
``get_dag_safe_predecessors`` constructs :math:`R_\\sigma(i)` from Eq.
(``eq:dag-safe-set``) and Theorem (``thm:conditioning``); on a rooted forest
it reduces to the ancestor set used by Algorithm 1. ``descendants`` and
``relevance_neighbors`` are the propagation targets in Proposition
(``prop:compression``) and the supplement's general-DAG extension.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import yaml


DAG = dict[int, tuple[int, ...]]


class DAGValidationError(ValueError):
    """Raised when a DAG or rooted-forest schedule is invalid."""


@dataclass(frozen=True)
class RootedForestSpec:
    """Validated dependency schedule; non-forest DAGs require explicit opt-in."""

    num_agents: int
    adjacency: DAG
    edges: tuple[tuple[int, int], ...]
    topological_order: tuple[int, ...]
    agent_names: tuple[str, ...]
    parents: tuple[tuple[int, ...], ...]
    ancestors: tuple[tuple[int, ...], ...]
    descendants: tuple[tuple[int, ...], ...]
    relevance_neighbors: tuple[tuple[int, ...], ...]
    predecessors: tuple[tuple[int, ...], ...]
    trainable: bool
    metadata: dict[str, object]

    def cond_set_sizes(self) -> dict[int, dict[str, int]]:
        return {
            agent_id: {
                "happo": len(self.predecessors[agent_id]),
                "ancestor": len(self.ancestors[agent_id]),
                "dag_safe": sum(
                    predecessor in self.relevance_neighbors[agent_id]
                    for predecessor in self.predecessors[agent_id]
                ),
            }
            for agent_id in range(self.num_agents)
        }


def _normalize_edges(num_agents: int, edges: Iterable[Iterable[int]]) -> tuple[tuple[int, int], ...]:
    normalized: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for raw_edge in edges:
        edge = tuple(int(node) for node in raw_edge)
        if len(edge) != 2:
            raise DAGValidationError(f"invalid edge {raw_edge!r}")
        parent, child = edge
        if not 0 <= parent < num_agents or not 0 <= child < num_agents:
            raise DAGValidationError(f"edge {edge} is out of range for {num_agents} agents")
        if parent == child:
            raise DAGValidationError(f"self loop is not allowed: {edge}")
        if edge in seen:
            raise DAGValidationError(f"duplicate edge detected: {edge}")
        seen.add(edge)
        normalized.append(edge)
    return tuple(normalized)


def build_dag(num_agents: int, edges: Iterable[Iterable[int]]) -> DAG:
    """Build adjacency in `child -> parents` form."""

    adjacency: dict[int, list[int]] = {agent_id: [] for agent_id in range(num_agents)}
    for parent, child in _normalize_edges(num_agents, edges):
        adjacency[child].append(parent)
    return {agent_id: tuple(sorted(parents)) for agent_id, parents in adjacency.items()}


def topological_sort(dag: Mapping[int, Iterable[int]]) -> list[int]:
    """Return a deterministic topological order."""

    num_agents = len(dag)
    indegree = {node: 0 for node in dag}
    children = {node: [] for node in dag}
    for child, parents in dag.items():
        indegree[child] = len(tuple(parents))
        for parent in parents:
            if parent not in dag:
                raise DAGValidationError(f"parent {parent} missing from DAG")
            children[parent].append(child)

    ready = sorted(node for node, degree in indegree.items() if degree == 0)
    order: list[int] = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for child in sorted(children[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
                ready.sort()

    if len(order) != num_agents:
        raise DAGValidationError("graph contains a cycle")
    return order


def sample_topological_order(
    dag: Mapping[int, Iterable[int]],
    *,
    rng: random.Random | None = None,
) -> list[int]:
    """Return Algorithm 1's random valid topological order.

    Sampling uses random tie-breaking among currently ready nodes while preserving
    all parent-before-child constraints. This is randomized Kahn sorting from
    Algorithm 1, line 1.
    """

    sampler = rng or random
    num_agents = len(dag)
    indegree = {node: 0 for node in dag}
    children = {node: [] for node in dag}
    for child, parents in dag.items():
        indegree[child] = len(tuple(parents))
        for parent in parents:
            if parent not in dag:
                raise DAGValidationError(f"parent {parent} missing from DAG")
            children[parent].append(child)

    ready = [node for node, degree in indegree.items() if degree == 0]
    order: list[int] = []
    while ready:
        node_index = sampler.randrange(len(ready))
        node = ready.pop(node_index)
        order.append(node)
        for child in sorted(children[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)

    if len(order) != num_agents:
        raise DAGValidationError("graph contains a cycle")
    return order


def sample_priority_topological_order(
    dag: Mapping[int, Iterable[int]],
    priority_scores: Mapping[int, int | float],
    *,
    rng: random.Random | None = None,
) -> list[int]:
    """Return a valid topological order with greedy frontier priority.

    At each step, choose a ready node with the highest priority score. Ties are
    broken uniformly at random so the order remains stochastic when multiple
    equally important frontier nodes are available.
    """

    sampler = rng or random
    num_agents = len(dag)
    indegree = {node: 0 for node in dag}
    children = {node: [] for node in dag}
    for child, parents in dag.items():
        indegree[child] = len(tuple(parents))
        for parent in parents:
            if parent not in dag:
                raise DAGValidationError(f"parent {parent} missing from DAG")
            children[parent].append(child)

    missing_nodes = [node for node in dag if node not in priority_scores]
    if missing_nodes:
        raise DAGValidationError(
            f"priority_scores missing nodes {sorted(missing_nodes)}"
        )

    ready = [node for node, degree in indegree.items() if degree == 0]
    order: list[int] = []
    while ready:
        max_priority = max(float(priority_scores[node]) for node in ready)
        candidates = [
            node for node in ready if float(priority_scores[node]) == max_priority
        ]
        node = candidates[sampler.randrange(len(candidates))]
        ready.remove(node)
        order.append(node)
        for child in sorted(children[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)

    if len(order) != num_agents:
        raise DAGValidationError("graph contains a cycle")
    return order


def sample_weighted_topological_order(
    dag: Mapping[int, Iterable[int]],
    priority_scores: Mapping[int, int | float],
    *,
    temperature: float = 1.0,
    uniform_mix: float = 0.0,
    rng: random.Random | None = None,
) -> list[int]:
    """Return a valid topological order with weighted frontier sampling.

    Each step samples from the current legal frontier. Sampling probabilities are
    a convex combination of a softmax over the provided priority scores and a
    uniform distribution over the frontier. This preserves stochasticity while
    biasing the order toward higher-priority nodes.
    """

    if temperature <= 0.0:
        raise DAGValidationError("temperature must be positive")
    if not 0.0 <= uniform_mix <= 1.0:
        raise DAGValidationError("uniform_mix must be in [0, 1]")

    sampler = rng or random
    num_agents = len(dag)
    indegree = {node: 0 for node in dag}
    children = {node: [] for node in dag}
    for child, parents in dag.items():
        indegree[child] = len(tuple(parents))
        for parent in parents:
            if parent not in dag:
                raise DAGValidationError(f"parent {parent} missing from DAG")
            children[parent].append(child)

    missing_nodes = [node for node in dag if node not in priority_scores]
    if missing_nodes:
        raise DAGValidationError(
            f"priority_scores missing nodes {sorted(missing_nodes)}"
        )

    ready = [node for node, degree in indegree.items() if degree == 0]
    order: list[int] = []
    while ready:
        logits = [float(priority_scores[node]) / float(temperature) for node in ready]
        max_logit = max(logits)
        exp_logits = [math.exp(logit - max_logit) for logit in logits]
        exp_total = sum(exp_logits)
        frontier_size = len(ready)
        weights = []
        for exp_value in exp_logits:
            soft_prob = exp_value / exp_total if exp_total > 0.0 else 1.0 / frontier_size
            mixed_prob = (1.0 - uniform_mix) * soft_prob + uniform_mix / frontier_size
            weights.append(mixed_prob)

        node = sampler.choices(ready, weights=weights, k=1)[0]
        ready.remove(node)
        order.append(node)
        for child in sorted(children[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)

    if len(order) != num_agents:
        raise DAGValidationError("graph contains a cycle")
    return order


def descendant_priority_scores(
    dag: Mapping[int, Iterable[int]],
) -> dict[int, int]:
    """Return static priority scores equal to each node's descendant count."""

    descendants = _get_all_descendants(dag)
    return {node: len(descendants[node]) for node in dag}


def get_ancestors(dag: Mapping[int, Iterable[int]], agent_id: int) -> set[int]:
    """Return all ancestors of a node."""

    if agent_id not in dag:
        raise DAGValidationError(f"agent {agent_id} missing from DAG")
    ancestors: set[int] = set()
    frontier = list(dag[agent_id])
    while frontier:
        parent = frontier.pop()
        if parent in ancestors:
            continue
        ancestors.add(parent)
        frontier.extend(dag[parent])
    return ancestors


def get_all_ancestors(dag: Mapping[int, Iterable[int]]) -> dict[int, set[int]]:
    """Return ancestor sets for every agent."""

    return {agent_id: get_ancestors(dag, agent_id) for agent_id in dag}


def _get_all_descendants(dag: Mapping[int, Iterable[int]]) -> dict[int, set[int]]:
    children = {node: set() for node in dag}
    for child, parents in dag.items():
        for parent in parents:
            children[parent].add(child)

    descendants = {node: set() for node in dag}
    for node in reversed(topological_sort(dag)):
        for child in children[node]:
            descendants[node].add(child)
            descendants[node].update(descendants[child])
    return descendants


def get_downstream_relevance_neighbors(
    dag: Mapping[int, Iterable[int]],
) -> dict[int, set[int]]:
    """Return agents that share at least one node in their descendant closures.

    For a general dependency DAG, two agents are downstream-relevant when their
    inclusive descendant closures intersect. In a topological update order, an
    earlier downstream-relevant agent can affect the later agent's local
    advantage through a shared descendant, including direct and indirect
    co-parent motifs. This is the symmetric relation used to construct
    :math:`R_\\sigma(i)` in Eq. (``eq:dag-safe-set``).
    """

    descendants = _get_all_descendants(dag)
    closures = {node: descendants[node] | {node} for node in dag}
    neighbors = {node: set() for node in dag}
    nodes = sorted(dag)
    for left_index, left in enumerate(nodes):
        for right in nodes[left_index + 1 :]:
            if closures[left].intersection(closures[right]):
                neighbors[left].add(right)
                neighbors[right].add(left)
    return neighbors


def get_dag_safe_predecessors(
    dag: Mapping[int, Iterable[int]],
    topological_order: Iterable[int] | None = None,
) -> dict[int, tuple[int, ...]]:
    """Return the exact worst-case retained predecessor set for a DAG order.

    The retained set for agent i is the intersection of its statistical
    predecessors with agents sharing a downstream node with i. Under the
    paper's graph-local model assumptions, predecessor ratios outside this set
    may be marginalized from the ideal local-advantage surrogate. On a rooted
    forest the set reduces exactly to the ancestors of i. This is the
    executable definition of Eq. (``eq:dag-safe-set``), not a learned graph
    estimator.
    """

    order = _validate_topological_order(dag, topological_order)
    neighbors = get_downstream_relevance_neighbors(dag)
    retained: dict[int, tuple[int, ...]] = {}
    for index, agent_id in enumerate(order):
        retained[agent_id] = tuple(
            predecessor
            for predecessor in order[:index]
            if predecessor in neighbors[agent_id]
        )
    return retained


def is_rooted_forest(dag: Mapping[int, Iterable[int]]) -> bool:
    """Validate the rooted-forest assumption."""

    try:
        topological_sort(dag)
    except DAGValidationError:
        return False
    return all(len(tuple(parents)) <= 1 for parents in dag.values())


def _validate_topological_order(
    dag: Mapping[int, Iterable[int]],
    proposed_order: Iterable[int] | None,
) -> tuple[int, ...]:
    default_order = tuple(topological_sort(dag))
    if proposed_order is None:
        return default_order

    order = tuple(int(node) for node in proposed_order)
    if sorted(order) != list(range(len(dag))):
        raise DAGValidationError("topological_order must be a permutation of 0..n-1")
    position = {node: idx for idx, node in enumerate(order)}
    invalid_edges = [
        (parent, child)
        for child, parents in dag.items()
        for parent in parents
        if position[parent] >= position[child]
    ]
    if invalid_edges:
        raise DAGValidationError(f"topological_order violates edges {invalid_edges}")
    return order


def spec_from_edges(
    num_agents: int,
    edges: Iterable[Iterable[int]],
    *,
    agent_names: Iterable[str] | None = None,
    topological_order: Iterable[int] | None = None,
    trainable: bool = True,
    metadata: Mapping[str, object] | None = None,
    allow_non_forest: bool = False,
) -> RootedForestSpec:
    """Build a validated dependency schedule from raw edges.

    `allow_non_forest` is intentionally opt-in because the default ancestor
    factor is exact only on rooted forests. A general DAG is theorem-aligned
    only when the caller selects the DAG-safe retained-factor strategy. This
    guard enforces the distinction between forest Algorithm 1 and the
    supplement's arbitrary-DAG safe set.
    """

    adjacency = build_dag(num_agents, edges)
    if not allow_non_forest and not is_rooted_forest(adjacency):
        raise DAGValidationError(
            "ancestor-conditioned R-HAPPO requires a rooted forest; "
            "set allow_non_forest=True only with an explicit factor strategy"
        )
    topological_sort(adjacency)
    resolved_order = _validate_topological_order(adjacency, topological_order)
    all_ancestors = get_all_ancestors(adjacency)
    all_descendants = _get_all_descendants(adjacency)
    relevance_neighbors = get_downstream_relevance_neighbors(adjacency)
    predecessors = [tuple() for _ in range(num_agents)]
    for index, agent_id in enumerate(resolved_order):
        predecessors[agent_id] = tuple(resolved_order[:index])

    normalized_names = (
        tuple(agent_names)
        if agent_names is not None
        else tuple(f"agent_{agent_id}" for agent_id in range(num_agents))
    )
    if len(normalized_names) != num_agents:
        raise DAGValidationError("agent_names length must match n_agents")

    normalized_edges = _normalize_edges(num_agents, edges)
    return RootedForestSpec(
        num_agents=num_agents,
        adjacency=adjacency,
        edges=normalized_edges,
        topological_order=resolved_order,
        agent_names=normalized_names,
        parents=tuple(adjacency[agent_id] for agent_id in range(num_agents)),
        ancestors=tuple(
            tuple(sorted(all_ancestors[agent_id])) for agent_id in range(num_agents)
        ),
        descendants=tuple(
            tuple(sorted(all_descendants[agent_id])) for agent_id in range(num_agents)
        ),
        relevance_neighbors=tuple(
            tuple(sorted(relevance_neighbors[agent_id]))
            for agent_id in range(num_agents)
        ),
        predecessors=tuple(predecessors),
        trainable=bool(trainable),
        metadata=dict(metadata or {}),
    )


def load_dag(
    config_path: str | Path,
    *,
    allow_non_forest: bool = False,
) -> DAG:
    """Load a DAG YAML and return `child -> parents` adjacency."""

    return load_rooted_forest_spec(
        config_path,
        allow_non_forest=allow_non_forest,
    ).adjacency


def load_rooted_forest_spec(
    config_path: str | Path,
    *,
    allow_non_forest: bool = False,
) -> RootedForestSpec:
    """Load and validate a dependency-DAG YAML schedule.

    The default preserves the sparse ancestor-conditioned forest contract.
    `allow_non_forest=True` permits either an approximate ancestor-only stress
    test or the theorem-aligned DAG-safe factor strategy selected by the caller.
    """

    path = Path(config_path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        num_agents = int(payload["n_agents"])
        edges = payload["edges"]
    except KeyError as exc:
        raise DAGValidationError(f"missing required DAG field: {exc}") from exc

    reserved_keys = {"n_agents", "edges", "agent_names", "topological_order", "trainable"}
    metadata = dict(payload.get("metadata") or {})
    for key, value in payload.items():
        if key not in reserved_keys and key != "metadata":
            metadata.setdefault(key, value)

    return spec_from_edges(
        num_agents=num_agents,
        edges=edges,
        agent_names=payload.get("agent_names"),
        topological_order=payload.get("topological_order"),
        trainable=payload.get("trainable", True),
        metadata=metadata,
        allow_non_forest=allow_non_forest,
    )

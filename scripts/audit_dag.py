#!/usr/bin/env python3
"""Deterministic finite audit of the AAAI-27 arbitrary-DAG claims.

This is a numerical stress test, not a proof.  It enumerates forward-edge DAGs,
all of their topological orders, and deterministic graph-local value tables.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations, permutations, product
from math import prod
from pathlib import Path


def _probability(action: tuple[int, ...], probabilities: list[float]) -> float:
    return prod(probabilities[j] if action[j] else 1.0 - probabilities[j] for j in range(len(action)))


def _ancestors(parents: list[set[int]], node: int) -> set[int]:
    result: set[int] = set()
    frontier = list(parents[node])
    while frontier:
        current = frontier.pop()
        if current not in result:
            result.add(current)
            frontier.extend(parents[current])
    return result


def run_audit(num_agents: int = 4, table_trials: int = 3, tolerance: float = 1e-10) -> dict[str, object]:
    if num_agents < 2 or num_agents > 5:
        raise ValueError("num_agents must be between 2 and 5")
    if table_trials < 1:
        raise ValueError("table_trials must be positive")

    nodes = tuple(range(num_agents))
    edge_slots = list(combinations(nodes, 2))
    old_base = (0.21, 0.37, 0.58, 0.73, 0.44)
    new_base = (0.64, 0.29, 0.81, 0.46, 0.67)
    old = list(old_base[:num_agents])
    new = list(new_base[:num_agents])
    epsilon = 0.2
    all_actions = tuple(product((0, 1), repeat=num_agents))
    counts = {"pointwise": 0, "local_surrogate": 0, "joint_gradient": 0}
    maxima = {key: 0.0 for key in counts}
    topological_orders = 0

    for graph_mask in range(1 << len(edge_slots)):
        edges = [edge for bit, edge in enumerate(edge_slots) if graph_mask >> bit & 1]
        parents = [set() for _ in nodes]
        for parent, child in edges:
            parents[child].add(parent)
        ancestor_sets = [_ancestors(parents, node) for node in nodes]
        descendant_sets = [
            {candidate for candidate in nodes if node in ancestor_sets[candidate]}
            for node in nodes
        ]
        orders = [
            order
            for order in permutations(nodes)
            if all(order.index(parent) < order.index(child) for parent, child in edges)
        ]
        topological_orders += len(orders)

        for order in orders:
            positions = {node: position for position, node in enumerate(order)}
            for trial in range(table_trials):
                local_tables = []
                for node in nodes:
                    closure = sorted(ancestor_sets[node] | {node})
                    table = {
                        bits: (
                            (
                                (graph_mask + 3) * 97
                                + (trial + 1) * 53
                                + (node + 5) * 31
                                + sum((bit + 1) * (value + 2) * 17 for bit, value in enumerate(bits))
                            )
                            % 211
                            - 105
                        )
                        / 37.0
                        for bits in product((0, 1), repeat=len(closure))
                    }
                    local_tables.append((closure, table))

                q_values = {
                    action: sum(table[tuple(action[j] for j in closure)] for closure, table in local_tables)
                    for action in all_actions
                }
                state_value = sum(_probability(action, old) * value for action, value in q_values.items())
                joint_advantage = {action: value - state_value for action, value in q_values.items()}

                for agent in nodes:
                    position = positions[agent]
                    predecessors = set(order[:position])
                    downstream_closures = set().union(
                        *(ancestor_sets[node] | {node} for node in descendant_sets[agent] | {agent})
                    )
                    retained = predecessors & downstream_closures

                    def marginal(prefix_length: int, sampled_action: tuple[int, ...]) -> float:
                        total = 0.0
                        for future in product((0, 1), repeat=num_agents - prefix_length):
                            completed = list(sampled_action)
                            weight = 1.0
                            for index, node in enumerate(order[prefix_length:]):
                                completed[node] = future[index]
                                weight *= old[node] if future[index] else 1.0 - old[node]
                            total += weight * q_values[tuple(completed)]
                        return total

                    local_advantage = {
                        action: marginal(position + 1, action) - marginal(position, action)
                        for action in all_actions
                    }
                    groups: dict[tuple[int, ...], list[float]] = {}
                    for action, value in local_advantage.items():
                        key = tuple(action[node] for node in sorted(retained | {agent}))
                        groups.setdefault(key, []).append(value)
                    pointwise_error = max((max(values) - min(values) for values in groups.values()), default=0.0)
                    maxima["pointwise"] = max(maxima["pointwise"], abs(pointwise_error))
                    counts["pointwise"] += 1

                    full_local = retained_local = 0.0
                    full_gradient = retained_gradient = 0.0
                    for action in all_actions:
                        sampling_weight = _probability(action, old)
                        ratios = [
                            (new[node] if action[node] else 1.0 - new[node])
                            / (old[node] if action[node] else 1.0 - old[node])
                            for node in nodes
                        ]
                        advantage = local_advantage[action]
                        current_ratio = ratios[agent]
                        clipped_ratio = max(1.0 - epsilon, min(1.0 + epsilon, current_ratio))
                        clipped_term = min(current_ratio * advantage, clipped_ratio * advantage)
                        full_factor = prod(ratios[node] for node in predecessors)
                        retained_factor = prod(ratios[node] for node in retained)
                        full_local += sampling_weight * full_factor * clipped_term
                        retained_local += sampling_weight * retained_factor * clipped_term
                        logit_score = action[agent] - new[agent]
                        full_gradient += (
                            sampling_weight
                            * full_factor
                            * current_ratio
                            * logit_score
                            * joint_advantage[action]
                        )
                        retained_gradient += (
                            sampling_weight
                            * retained_factor
                            * current_ratio
                            * logit_score
                            * joint_advantage[action]
                        )

                    local_error = abs(full_local - retained_local)
                    gradient_error = abs(full_gradient - retained_gradient)
                    maxima["local_surrogate"] = max(maxima["local_surrogate"], local_error)
                    maxima["joint_gradient"] = max(maxima["joint_gradient"], gradient_error)
                    counts["local_surrogate"] += 1
                    counts["joint_gradient"] += 1
                    if max(abs(pointwise_error), local_error, gradient_error) > tolerance:
                        raise AssertionError(
                            f"DAG audit failed: edges={edges}, order={order}, agent={agent}, "
                            f"errors={(pointwise_error, local_error, gradient_error)}"
                        )

    return {
        "schema_version": 1,
        "status": "PASS",
        "num_agents": num_agents,
        "graph_count": 1 << len(edge_slots),
        "topological_order_count": topological_orders,
        "table_trials": table_trials,
        "checks": counts,
        "max_abs_error": maxima,
        "tolerance": tolerance,
        "scope_note": "Finite exact-enumeration audit; not a proof of the general theorem.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-agents", type=int, default=4)
    parser.add_argument("--table-trials", type=int, default=3)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_audit(args.num_agents, args.table_trials, args.tolerance)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()

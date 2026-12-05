from pathlib import Path

import pytest

from rhappo.utils.dag_utils import (
    DAGValidationError,
    descendant_priority_scores,
    get_all_ancestors,
    get_dag_safe_predecessors,
    get_downstream_relevance_neighbors,
    load_rooted_forest_spec,
    sample_priority_topological_order,
    sample_topological_order,
    sample_weighted_topological_order,
    spec_from_edges,
    topological_sort,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_topological_sort_and_ancestors():
    spec = spec_from_edges(5, [(0, 1), (1, 2), (0, 3), (3, 4)])
    assert tuple(topological_sort(spec.adjacency)) == (0, 1, 2, 3, 4)
    assert get_all_ancestors(spec.adjacency)[2] == {0, 1}
    assert spec.descendants[0] == (1, 2, 3, 4)


def test_sample_topological_order_respects_edges():
    spec = spec_from_edges(6, [(0, 1), (1, 2), (0, 3), (3, 4), (4, 5)])
    for _ in range(20):
        order = sample_topological_order(spec.adjacency)
        assert sorted(order) == list(range(6))
        position = {node: index for index, node in enumerate(order)}
        for child, parents in spec.adjacency.items():
            for parent in parents:
                assert position[parent] < position[child]


def test_dedicated_topological_rng_is_reproducible_and_isolated():
    import random

    spec = spec_from_edges(6, [(0, 2), (1, 3), (2, 4), (3, 5)])
    global_state = random.getstate()

    first = sample_topological_order(spec.adjacency, rng=random.Random(19))
    second = sample_topological_order(spec.adjacency, rng=random.Random(19))

    assert first == second
    assert random.getstate() == global_state


def test_priority_topological_order_prefers_high_descendant_frontier_nodes():
    spec = spec_from_edges(
        8,
        [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (2, 6), (3, 7)],
    )

    scores = descendant_priority_scores(spec.adjacency)
    order = sample_priority_topological_order(spec.adjacency, scores)

    assert order[0] == 0
    assert order[1] == 2
    position = {node: index for index, node in enumerate(order)}
    for child, parents in spec.adjacency.items():
        for parent in parents:
            assert position[parent] < position[child]


def test_weighted_topological_order_biases_toward_higher_priority_frontier_nodes():
    spec = spec_from_edges(
        8,
        [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (2, 6), (3, 7)],
    )

    raw_scores = descendant_priority_scores(spec.adjacency)
    max_score = max(raw_scores.values())
    scores = {node: value / max_score for node, value in raw_scores.items()}

    random_counts = {1: 0, 2: 0, 3: 0}
    import random

    random.seed(0)
    for _ in range(400):
        order = sample_weighted_topological_order(
            spec.adjacency,
            scores,
            temperature=1.0,
            uniform_mix=0.15,
        )
        random_counts[order[1]] += 1
        position = {node: index for index, node in enumerate(order)}
        for child, parents in spec.adjacency.items():
            for parent in parents:
                assert position[parent] < position[child]

    assert random_counts[2] > random_counts[1]
    assert random_counts[2] > random_counts[3]


def test_reject_cycle():
    with pytest.raises(DAGValidationError):
        spec_from_edges(3, [(0, 1), (1, 2), (2, 0)])


def test_reject_multi_parent():
    with pytest.raises(DAGValidationError):
        spec_from_edges(3, [(0, 2), (1, 2)])


def test_allow_non_forest_is_explicit():
    with pytest.raises(DAGValidationError):
        load_rooted_forest_spec(
            REPO_ROOT
            / "tests"
            / "fixtures"
            / "coparent_six.yaml"
        )

    spec = load_rooted_forest_spec(
        REPO_ROOT
        / "tests"
        / "fixtures"
        / "coparent_six.yaml",
        allow_non_forest=True,
    )
    assert spec.num_agents == 6
    assert spec.parents[5] == (3, 4)
    assert set(spec.ancestors[5]) == {0, 1, 2, 3, 4}


def test_ant_condition_set_sizes_match_docs():
    spec_a = load_rooted_forest_spec(
        REPO_ROOT / "rhappo" / "configs" / "dags" / "ant_8_agent_a.yaml"
    )
    assert len(spec_a.predecessors[7]) == 7
    assert len(spec_a.ancestors[7]) == 1


def test_dag_safe_predecessors_add_direct_coparent_in_order():
    spec = spec_from_edges(
        4,
        [(0, 1), (0, 2), (1, 3), (2, 3)],
        topological_order=(0, 1, 2, 3),
        allow_non_forest=True,
    )

    retained = get_dag_safe_predecessors(
        spec.adjacency,
        spec.topological_order,
    )

    assert retained[0] == ()
    assert retained[1] == (0,)
    assert retained[2] == (0, 1)
    assert retained[3] == (0, 1, 2)
    assert 1 in spec.relevance_neighbors[2]
    assert 2 in spec.relevance_neighbors[1]


def test_dag_safe_predecessors_follow_sampled_coparent_order():
    spec = spec_from_edges(
        4,
        [(0, 1), (0, 2), (1, 3), (2, 3)],
        allow_non_forest=True,
    )

    retained = get_dag_safe_predecessors(
        spec.adjacency,
        (0, 2, 1, 3),
    )

    assert retained[1] == (0, 2)
    assert retained[2] == (0,)


def test_dag_safe_predecessors_remove_disconnected_branches():
    spec = spec_from_edges(6, [(0, 1), (1, 2), (3, 4), (4, 5)])

    retained = get_dag_safe_predecessors(
        spec.adjacency,
        (0, 1, 2, 3, 4, 5),
    )

    assert retained[4] == (3,)
    assert retained[5] == (3, 4)
    assert 0 not in retained[4]
    assert 1 not in retained[5]


def test_dag_safe_predecessors_equal_ancestors_on_rooted_forest():
    spec = spec_from_edges(
        7,
        [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)],
    )
    retained = get_dag_safe_predecessors(
        spec.adjacency,
        spec.topological_order,
    )

    for agent_id in range(spec.num_agents):
        assert set(retained[agent_id]) == set(spec.ancestors[agent_id])


def test_supply_ant_dag_safe_mask_keeps_compression_and_coparents():
    spec = load_rooted_forest_spec(
        REPO_ROOT
        / "tests"
        / "fixtures"
        / "coparent_eight.yaml",
        allow_non_forest=True,
    )
    retained = get_dag_safe_predecessors(
        spec.adjacency,
        spec.topological_order,
    )

    assert sum(map(len, retained.values())) == 10
    assert sum(map(len, spec.ancestors)) == 7
    assert sum(map(len, spec.predecessors)) == 28
    assert retained[2] == (0,)
    assert retained[4] == (2,)
    assert retained[6] == (4,)


def test_downstream_relevance_is_symmetric():
    dag = spec_from_edges(
        5,
        [(0, 2), (1, 2), (2, 3)],
        allow_non_forest=True,
    ).adjacency
    neighbors = get_downstream_relevance_neighbors(dag)

    for left, adjacent in neighbors.items():
        for right in adjacent:
            assert left in neighbors[right]

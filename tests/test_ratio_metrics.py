import numpy as np

from rhappo.algorithms.ratios import compute_factor_trajectories
from rhappo.utils.dag_utils import spec_from_edges
from rhappo.utils.metrics import (
    compare_clipped_surrogate_statistics,
    compare_ratio_statistics,
    finite_metric_dict,
    summarize_ratio_statistics,
)


def test_compute_factor_trajectories_on_forest():
    spec = spec_from_edges(4, [(0, 1), (2, 3)])
    deltas = {
        0: np.array([2.0, 2.0]),
        1: np.array([3.0, 3.0]),
        2: np.array([5.0, 5.0]),
        3: np.array([7.0, 7.0]),
    }
    factors = compute_factor_trajectories(spec, deltas)

    np.testing.assert_allclose(factors[0]["happo"], np.array([1.0, 1.0]))
    np.testing.assert_allclose(factors[1]["ancestor"], np.array([2.0, 2.0]))
    np.testing.assert_allclose(factors[2]["ancestor"], np.array([1.0, 1.0]))
    np.testing.assert_allclose(factors[2]["happo"], np.array([6.0, 6.0]))
    np.testing.assert_allclose(factors[3]["ancestor"], np.array([5.0, 5.0]))
    for agent_id in range(spec.num_agents):
        np.testing.assert_allclose(
            factors[agent_id]["dag_safe"],
            factors[agent_id]["ancestor"],
        )


def test_ratio_statistics_compare_variance():
    happo = np.array([1.0, 2.0, 3.0, 4.0])
    ancestor = np.array([1.0, 1.5, 2.0, 2.5])
    comparison = compare_ratio_statistics(happo, ancestor)
    assert comparison["happo_variance"] > comparison["ancestor_variance"]
    assert comparison["variance_ratio"] > 1.0


def test_summarize_ratio_statistics_tracks_mean_and_ess():
    stats = summarize_ratio_statistics([1.0, 1.0, 2.0, 2.0])
    assert stats["mean"] == 1.5
    assert stats["count"] == 4
    assert 0.0 < stats["normalized_ess"] <= 1.0


def test_finite_metric_dict_drops_non_finite_values():
    metrics = finite_metric_dict({"ok": 1.0, "pos_inf": float("inf"), "nan": float("nan")})
    assert metrics == {"ok": 1.0}


def test_clipped_surrogate_statistics_use_the_same_local_ppo_term():
    stats = compare_clipped_surrogate_statistics(
        predecessor_factor=[1.0, 2.0, 3.0, 4.0],
        ancestor_factor=[1.0, 1.0, 1.0, 1.0],
        current_ratio=[0.7, 0.9, 1.1, 1.4],
        advantages=[-1.0, 1.0, -1.0, 1.0],
        clip_param=0.2,
        active_mask=[1.0, 1.0, 0.0, 1.0],
    )

    predecessor_samples = np.array([-0.8, 1.8, 4.8])
    ancestor_samples = np.array([-0.8, 0.9, 1.2])
    assert stats["count"] == 3.0
    assert stats["clip_fraction"] == 2.0 / 3.0
    assert stats["predecessor_mean"] == np.mean(predecessor_samples)
    assert stats["ancestor_mean"] == np.mean(ancestor_samples)
    assert stats["mean_gap"] == np.mean(ancestor_samples - predecessor_samples)


def test_clipped_surrogate_statistics_reject_mismatched_inputs():
    import pytest

    with pytest.raises(ValueError, match="matching sizes"):
        compare_clipped_surrogate_statistics(
            predecessor_factor=[1.0, 2.0],
            ancestor_factor=[1.0],
            current_ratio=[1.0, 1.0],
            advantages=[1.0, 1.0],
            clip_param=0.2,
        )


def test_compute_factor_trajectories_keeps_preceding_coparent_on_dag():
    spec = spec_from_edges(
        4,
        [(0, 1), (0, 2), (1, 3), (2, 3)],
        topological_order=(0, 1, 2, 3),
        allow_non_forest=True,
    )
    deltas = {
        0: np.array([2.0]),
        1: np.array([3.0]),
        2: np.array([5.0]),
        3: np.array([7.0]),
    }

    factors = compute_factor_trajectories(spec, deltas)

    np.testing.assert_allclose(factors[2]["ancestor"], np.array([2.0]))
    np.testing.assert_allclose(factors[2]["dag_safe"], np.array([6.0]))
    np.testing.assert_allclose(factors[2]["happo"], np.array([6.0]))

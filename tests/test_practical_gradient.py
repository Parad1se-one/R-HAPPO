import importlib.util
from pathlib import Path

import numpy as np

from rhappo.utils.practical_gradient import (
    clipped_gradient_gap_certificate,
    ppo_clipping_event,
)


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "practical_boundary.py"
)
SPEC = importlib.util.spec_from_file_location("practical_gradient_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_ppo_clipping_event_uses_advantage_sign():
    ratio = np.asarray([1.3, 1.3, 0.7, 0.7, 1.0])
    advantage = np.asarray([1.0, -1.0, 1.0, -1.0, 1.0])
    assert ppo_clipping_event(ratio, advantage, 0.2).tolist() == [
        True,
        False,
        False,
        True,
        False,
    ]


def test_binary_counterexample_recovers_reported_gradients_and_bound():
    result = MODULE.binary_clipping_counterexample(0.0)
    assert np.isclose(result["full_gradient_norm"], 1.98)
    assert np.isclose(result["restricted_gradient_norm"], 1.28)
    assert np.isclose(result["gradient_gap"], 0.70)
    assert result["exact_unclipped_residual"] < 1e-12
    assert np.isclose(result["clipping_l1_term"], 0.70)
    assert result["gradient_gap"] <= result["l1_upper_bound"] + 1e-12
    assert result["gradient_gap"] <= result["cauchy_upper_bound"] + 1e-12


def test_certificate_bounds_approximate_advantage_case():
    for scale in (0.1, 0.25, 0.5):
        result = MODULE.binary_clipping_counterexample(scale)
        assert result["advantage_rmse"] > 0.0
        assert result["gradient_gap"] <= result["l1_upper_bound"] + 1e-12
        assert result["gradient_gap"] <= result["cauchy_upper_bound"] + 1e-12


def test_no_removed_factor_gives_zero_gap_and_bound():
    result = clipped_gradient_gap_certificate(
        removed_factor=np.ones(3),
        retained_factor=np.ones(3),
        current_ratio=np.asarray([0.8, 1.0, 1.2]),
        score=np.asarray([[1.0], [-1.0], [2.0]]),
        exact_advantage=np.asarray([1.0, -2.0, 0.5]),
        estimated_advantage=np.asarray([0.7, -1.5, 0.8]),
        clip_epsilon=0.2,
    )
    assert result["gradient_gap"] == 0.0
    assert result["l1_upper_bound"] == 0.0
    assert result["cauchy_upper_bound"] == 0.0

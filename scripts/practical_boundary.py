"""Exact binary audit of the practical clipped-gradient gap certificate."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from rhappo.utils.practical_gradient import clipped_gradient_gap_certificate


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs/practical_gradient_bound.csv"


def binary_clipping_counterexample(advantage_error: float = 0.0) -> dict[str, float]:
    """Enumerate the two-root clipping counterexample from the paper."""

    old_removed = 0.8
    new_removed = 0.3
    old_current = 0.8
    new_current = 0.5
    weights = []
    removed = []
    current = []
    scores = []
    exact_advantages = []
    estimated_advantages = []
    for removed_action, current_action in product((0, 1), repeat=2):
        weights.append(
            (old_removed if removed_action else 1.0 - old_removed)
            * (old_current if current_action else 1.0 - old_current)
        )
        removed.append(
            new_removed / old_removed
            if removed_action
            else (1.0 - new_removed) / (1.0 - old_removed)
        )
        current.append(
            new_current / old_current
            if current_action
            else (1.0 - new_current) / (1.0 - old_current)
        )
        scores.append(
            1.0 / new_current
            if current_action
            else -1.0 / (1.0 - new_current)
        )
        exact = current_action + 2.0 * removed_action - 2.4
        exact_advantages.append(exact)
        estimated_advantages.append(
            exact + advantage_error * (2.0 * removed_action - 1.0)
        )

    result = clipped_gradient_gap_certificate(
        removed_factor=np.asarray(removed),
        retained_factor=np.ones(4),
        current_ratio=np.asarray(current),
        score=np.asarray(scores),
        exact_advantage=np.asarray(exact_advantages),
        estimated_advantage=np.asarray(estimated_advantages),
        clip_epsilon=0.2,
        sample_weights=np.asarray(weights),
    )
    result["advantage_error_scale"] = float(advantage_error)
    return result


def render(output_path: Path) -> Path:
    rows = [binary_clipping_counterexample(value) for value in (0.0, 0.1, 0.25, 0.5)]
    frame = pd.DataFrame(rows)
    assert (frame["gradient_gap"] <= frame["l1_upper_bound"] + 1e-12).all()
    assert (frame["gradient_gap"] <= frame["cauchy_upper_bound"] + 1e-12).all()
    assert frame.iloc[0]["exact_unclipped_residual"] < 1e-12
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(render(args.output))


if __name__ == "__main__":
    main()

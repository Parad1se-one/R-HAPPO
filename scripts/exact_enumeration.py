"""Exact finite-action audit of the forest guarantee and DAG boundary."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "exact_audit"


def ratio(action: int, old_prob: float, new_prob: float) -> float:
    if action:
        return new_prob / old_prob
    return (1.0 - new_prob) / (1.0 - old_prob)


def clipped_term(action: int, advantage: float, epsilon: float = 0.2) -> float:
    current_ratio = ratio(action, old_prob=0.5, new_prob=0.65)
    clipped_ratio = np.clip(current_ratio, 1.0 - epsilon, 1.0 + epsilon)
    return float(min(current_ratio * advantage, clipped_ratio * advantage))


def forest_scaling(max_removed: int = 26) -> pd.DataFrame:
    current_values = np.asarray(
        [
            clipped_term(action, advantage=action - 0.5)
            for action in (0, 1)
        ],
        dtype=float,
    )
    current_mean = float(current_values.mean())
    current_second_moment = float(np.square(current_values).mean())
    ancestor_variance = current_second_moment - current_mean**2

    removed_first_moment = np.mean(
        [ratio(action, old_prob=0.5, new_prob=0.7) for action in (0, 1)]
    )
    removed_second_moment = np.mean(
        [ratio(action, old_prob=0.5, new_prob=0.7) ** 2 for action in (0, 1)]
    )
    rows = []
    for removed_count in range(max_removed + 1):
        predecessor_objective = removed_first_moment**removed_count * current_mean
        predecessor_second_moment = (
            removed_second_moment**removed_count * current_second_moment
        )
        predecessor_variance = predecessor_second_moment - current_mean**2
        rows.append(
            {
                "removed_ratios": removed_count,
                "predecessor_objective": predecessor_objective,
                "ancestor_objective": current_mean,
                "absolute_objective_error": abs(predecessor_objective - current_mean),
                "predecessor_variance": predecessor_variance,
                "ancestor_variance": ancestor_variance,
                "variance_ratio": predecessor_variance / ancestor_variance,
            }
        )
    return pd.DataFrame(rows)


def dag_boundary(max_coupling: float = 0.8, points: int = 41) -> pd.DataFrame:
    """Enumerate a co-parent DAG with one removable nuisance predecessor.

    The full predecessor product contains both the co-parent and nuisance ratios.
    The arbitrary-DAG safe mask retains the co-parent, whose action affects the
    current agent through their shared child, while integrating out the nuisance.
    Ancestor-only masking incorrectly drops the co-parent.
    """

    rows = []
    for coupling in np.linspace(0.0, max_coupling, points):
        predecessor_samples = []
        dag_safe_samples = []
        ancestor_samples = []
        for nuisance_action, coparent_action, current_action in product(
            (0, 1), repeat=3
        ):
            interaction = 1.0 + coupling * (2.0 * coparent_action - 1.0)
            advantage = (current_action - 0.5) * interaction
            local_term = clipped_term(current_action, advantage)
            coparent_ratio = ratio(coparent_action, old_prob=0.5, new_prob=0.7)
            nuisance_ratio = ratio(nuisance_action, old_prob=0.5, new_prob=0.8)
            predecessor_samples.append(
                nuisance_ratio * coparent_ratio * local_term
            )
            dag_safe_samples.append(coparent_ratio * local_term)
            ancestor_samples.append(local_term)

        predecessor_samples = np.asarray(predecessor_samples, dtype=float)
        dag_safe_samples = np.asarray(dag_safe_samples, dtype=float)
        ancestor_samples = np.asarray(ancestor_samples, dtype=float)
        predecessor_objective = float(predecessor_samples.mean())
        dag_safe_objective = float(dag_safe_samples.mean())
        ancestor_objective = float(ancestor_samples.mean())
        absolute_bias = abs(ancestor_objective - predecessor_objective)
        rows.append(
            {
                "coupling": coupling,
                "predecessor_objective": predecessor_objective,
                "dag_safe_objective": dag_safe_objective,
                "dag_safe_absolute_error": abs(
                    dag_safe_objective - predecessor_objective
                ),
                "dag_safe_relative_error_pct": 100.0
                * abs(dag_safe_objective - predecessor_objective)
                / abs(predecessor_objective),
                "ancestor_objective": ancestor_objective,
                "absolute_bias": absolute_bias,
                "relative_bias_pct": 100.0
                * absolute_bias
                / abs(predecessor_objective),
                "predecessor_variance": float(predecessor_samples.var()),
                "dag_safe_variance": float(dag_safe_samples.var()),
                "ancestor_variance": float(ancestor_samples.var()),
                "full_to_dag_safe_variance_ratio": float(
                    predecessor_samples.var() / dag_safe_samples.var()
                ),
            }
        )
    return pd.DataFrame(rows)


def render(output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    forest = forest_scaling()
    dag = dag_boundary()
    assert forest["absolute_objective_error"].max() < 1e-12
    assert forest["variance_ratio"].is_monotonic_increasing
    assert dag["dag_safe_absolute_error"].max() < 1e-12
    assert dag["dag_safe_relative_error_pct"].max() < 1e-12
    assert (dag["full_to_dag_safe_variance_ratio"] >= 1.0).all()
    assert abs(dag.iloc[0]["relative_bias_pct"]) < 1e-12
    assert dag["absolute_bias"].is_monotonic_increasing
    forest.to_csv(data_dir / "exact_forest_scaling.csv", index=False)
    dag.to_csv(data_dir / "exact_dag_boundary.csv", index=False)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.3), constrained_layout=True)

    axes[0].plot(
        forest["removed_ratios"],
        forest["predecessor_objective"],
        color="#3B668F",
        linewidth=2,
        label="Predecessor surrogate",
    )
    axes[0].plot(
        forest["removed_ratios"],
        forest["ancestor_objective"],
        color="#D36B3D",
        linestyle="--",
        linewidth=2,
        label="Ancestor surrogate",
    )
    axes[0].set_xlabel("Removed ratios")
    axes[0].set_ylabel("Expected surrogate")
    axes[0].set_title("(a) Objective equality")
    axes[0].legend(frameon=False, loc="best")
    axes[0].grid(alpha=0.25, linestyle="--")

    axes[1].plot(
        forest["removed_ratios"],
        forest["variance_ratio"],
        color="#3B668F",
        linewidth=2,
    )
    axes[1].axhline(1.0, color="#555555", linestyle="--", linewidth=1)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Removed ratios")
    axes[1].set_ylabel(r"$\mathrm{Var}_{pred}/\mathrm{Var}_{anc}$")
    axes[1].set_title("(b) Variance accumulation")
    axes[1].grid(alpha=0.25, linestyle="--")

    axes[2].plot(
        dag["coupling"],
        dag["relative_bias_pct"],
        color="#D36B3D",
        linewidth=2,
        label="Ancestor-only bias",
    )
    axes[2].plot(
        dag["coupling"],
        dag["dag_safe_relative_error_pct"],
        color="#3B668F",
        linestyle="--",
        linewidth=2,
        label="DAG-safe error",
    )
    axes[2].axhline(0.0, color="#555555", linestyle=":", linewidth=1)
    axes[2].set_xlabel("Co-parent coupling")
    axes[2].set_ylabel("Relative error (%)")
    axes[2].set_title("(c) DAG-safe boundary")
    axes[2].legend(frameon=False, loc="best", fontsize=8)
    axes[2].grid(alpha=0.25, linestyle="--")

    png_path = output_dir / "exactness_and_dag_boundary.png"
    pdf_path = output_dir / "exactness_and_dag_boundary.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    for path in render(args.output_dir):
        print(path)


if __name__ == "__main__":
    main()

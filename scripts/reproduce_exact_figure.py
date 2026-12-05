#!/usr/bin/env python3
"""Render the exact forest result and its general-DAG boundary."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from paper_plot_style import (
    BLUE,
    DOUBLE_COLUMN_THREE_PANEL,
    ORANGE,
    RED,
    assert_artists_inside,
    configure_style,
    save_figure,
    style_axis,
)


def render(data_dir: Path, output_stem: Path) -> tuple[Path, Path]:
    forest = pd.read_csv(data_dir / "exact_forest_scaling.csv")
    dag = pd.read_csv(data_dir / "exact_dag_boundary.csv")

    if forest["absolute_objective_error"].max() >= 1e-12:
        raise ValueError("forest equality audit no longer passes")
    if dag["dag_safe_absolute_error"].max() >= 1e-12:
        raise ValueError("DAG-safe equality audit no longer passes")

    configure_style()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=DOUBLE_COLUMN_THREE_PANEL,
        constrained_layout=True,
    )

    ax = axes[0]
    ax.plot(
        forest["removed_ratios"],
        forest["predecessor_objective"],
        color=BLUE,
        linewidth=2.2,
        label="Full predecessor",
    )
    ax.plot(
        forest["removed_ratios"],
        forest["ancestor_objective"],
        color=RED,
        linewidth=1.8,
        linestyle=(0, (4, 2)),
        label="Restricted ancestor",
    )
    style_axis(ax)
    ax.set_xlabel("Removed ratios")
    ax.set_ylabel("Expected surrogate")
    ax.set_title("(a) Exact forest equality")
    legend = ax.legend(loc="upper center")
    note = ax.text(
        0.50,
        0.22,
        "curves overlap; max gap = 0",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.1,
        color="#5D6877",
    )
    assert_artists_inside(fig, ax, [legend, note])

    ax = axes[1]
    ax.plot(
        forest["removed_ratios"],
        forest["variance_ratio"],
        color=BLUE,
        linewidth=2.2,
    )
    ax.axhline(1.0, color="#6B7480", linestyle=(0, (4, 2)), linewidth=1.0)
    style_axis(ax)
    ax.set_yscale("log")
    ax.set_xlabel("Removed ratios")
    ax.set_ylabel(r"$\mathrm{Var}_{full}/\mathrm{Var}_{restricted}$")
    ax.set_title("(b) Variance accumulation")
    endpoint = forest.iloc[-1]
    note = ax.annotate(
        f"{endpoint['variance_ratio']:.1f}x at {int(endpoint['removed_ratios'])}",
        xy=(endpoint["removed_ratios"], endpoint["variance_ratio"]),
        xytext=(-6, -18),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=7.2,
        color=BLUE,
        fontweight="semibold",
    )
    assert_artists_inside(fig, ax, [note])

    ax = axes[2]
    ax.plot(
        dag["coupling"],
        dag["relative_bias_pct"],
        color=ORANGE,
        linewidth=2.2,
        label="Ancestor-only",
    )
    ax.plot(
        dag["coupling"],
        dag["dag_safe_relative_error_pct"],
        color=BLUE,
        linewidth=1.8,
        linestyle=(0, (4, 2)),
        label="DAG-safe",
    )
    style_axis(ax)
    ax.set_xlabel("Co-parent coupling")
    ax.set_ylabel("Relative error (%)")
    ax.set_title("(c) General-DAG boundary")
    legend = ax.legend(loc="upper left")
    assert_artists_inside(fig, ax, [legend])

    return save_figure(fig, output_stem)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs/figures/exactness_and_dag_boundary",
    )
    args = parser.parse_args()
    for path in render(args.data_dir, args.output_stem):
        print(path)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate the paper's experiment-aligned HAPPO/R-HAPPO schematic."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "rhappo-method-figure-mpl"))

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from paper_plot_style import (
    BLUE,
    GOLD,
    GRID,
    INK,
    PANEL,
    POINT,
    RED,
    assert_artists_inside,
    configure_style,
    save_figure,
)


OUTPUT_STEM = Path(__file__).resolve().parents[1] / "outputs/figures/rhappo_method_schematic"
TARGET = 8


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str,
    linewidth: float,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            color=color,
            linewidth=linewidth,
            mutation_scale=8,
            shrinkA=9,
            shrinkB=9,
            zorder=1,
        )
    )


def node(
    ax: plt.Axes,
    position: tuple[float, float],
    label: int,
    *,
    face: str,
    edge: str,
    text_color: str = INK,
) -> None:
    x, y = position
    ax.scatter(
        [x],
        [y],
        s=255,
        facecolor=face,
        edgecolor=edge,
        linewidth=1.35,
        zorder=3,
    )
    ax.text(
        x,
        y,
        str(label),
        ha="center",
        va="center",
        color=text_color,
        fontsize=7.8,
        fontweight="semibold",
        zorder=4,
    )


def configure_panel(ax: plt.Axes, *, xmax: float = 1.0) -> None:
    ax.set_xlim(0.0, xmax)
    ax.set_ylim(0.0, 1.0)
    ax.set_facecolor(PANEL)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(0.7)


def main() -> None:
    configure_style()
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(7.0, 2.42),
        gridspec_kw={"width_ratios": [1.0, 1.18], "wspace": 0.10},
    )
    configure_panel(left)
    configure_panel(right, xmax=1.30)

    left.set_title("(a) HAPPO: all preceding policy shifts", pad=5)
    right.set_title("(b) R-HAPPO: ancestor-path policy shifts", pad=5)

    left_order = left.text(
        0.50,
        0.88,
        "legal order: 0, 1, 2, 3, 4, 5, 6, 7, 8",
        ha="center",
        va="center",
        fontsize=7.2,
        color=INK,
    )
    xs = [0.07 + 0.1075 * index for index in range(9)]
    y = 0.59
    for index in range(8):
        arrow(
            left,
            (xs[index], y),
            (xs[index + 1], y),
            color=POINT,
            linewidth=1.15,
        )
    for index, x in enumerate(xs):
        if index == TARGET:
            node(
                left,
                (x, y),
                index,
                face="#F5D57B",
                edge=GOLD,
            )
        else:
            node(
                left,
                (x, y),
                index,
                face="#F6DFDC",
                edge=RED,
            )

    left_factor = left.text(
        0.50,
        0.30,
        r"$F_{8}^{\mathrm{pred}}=\prod_{j=0}^{7}\rho_j$",
        ha="center",
        va="center",
        fontsize=9.0,
        color=INK,
    )
    left_count = left.text(
        0.50,
        0.13,
        "8 predecessor ratios",
        ha="center",
        va="center",
        fontsize=7.6,
        color=RED,
        fontweight="semibold",
    )

    positions = {
        0: (0.34, 0.83),
        1: (0.18, 0.62),
        2: (0.51, 0.62),
        3: (0.07, 0.38),
        4: (0.29, 0.38),
        5: (0.47, 0.38),
        6: (0.67, 0.38),
        7: (0.07, 0.13),
        8: (0.29, 0.13),
    }
    edges = (
        (0, 1),
        (0, 2),
        (1, 3),
        (1, 4),
        (2, 5),
        (2, 6),
        (3, 7),
        (4, 8),
    )
    retained_edges = {(0, 1), (1, 4), (4, 8)}
    for source, target in edges:
        retained = (source, target) in retained_edges
        arrow(
            right,
            positions[source],
            positions[target],
            color=BLUE if retained else POINT,
            linewidth=2.0 if retained else 1.0,
        )

    retained_nodes = {0, 1, 4}
    for index, position in positions.items():
        if index == TARGET:
            node(
                right,
                position,
                index,
                face="#F5D57B",
                edge=GOLD,
            )
        elif index in retained_nodes:
            node(
                right,
                position,
                index,
                face="#DCE7F2",
                edge=BLUE,
            )
        else:
            node(
                right,
                position,
                index,
                face="#EDF0F4",
                edge=POINT,
                text_color="#5E6876",
            )

    right_path = right.text(
        0.91,
        0.82,
        r"path: $0\rightarrow1\rightarrow4\rightarrow8$",
        ha="center",
        va="center",
        fontsize=7.4,
        color=INK,
    )
    right_factor = right.text(
        0.91,
        0.60,
        r"$F_{8}^{\mathrm{anc}}=\rho_0\rho_1\rho_4$",
        ha="center",
        va="center",
        fontsize=9.0,
        color=INK,
    )
    right_count = right.text(
        0.91,
        0.30,
        "3 retained ancestor ratios",
        ha="center",
        va="center",
        fontsize=7.6,
        color=BLUE,
        fontweight="semibold",
    )
    right_note = right.text(
        0.91,
        0.12,
        "gray branches are integrated out",
        ha="center",
        va="center",
        fontsize=7.0,
        color="#5E6876",
    )

    for ax, artists in (
        (left, (left_order, left_factor, left_count)),
        (right, (right_path, right_factor, right_count, right_note)),
    ):
        assert_artists_inside(fig, ax, artists, tolerance=2.0)

    fig.suptitle(
        "Target agent 8 in one nine-agent tree of the fixed SMAC forest",
        y=1.02,
        fontsize=8.8,
        fontweight="semibold",
        color=INK,
    )
    fig.subplots_adjust(left=0.025, right=0.985, bottom=0.06, top=0.86)
    png, pdf = save_figure(fig, OUTPUT_STEM, png_dpi=360)
    print(png)
    print(pdf)


if __name__ == "__main__":
    main()

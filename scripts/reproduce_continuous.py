#!/usr/bin/env python3
"""Render the matched Multi-Agent MuJoCo return comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_plot_style import (
    BLUE,
    DOUBLE_COLUMN_THREE_PANEL,
    RED,
    assert_artists_inside,
    configure_style,
    save_figure,
    style_axis,
)


PANELS = (
    ("walker2d_main", "(a) Walker2d"),
    ("ant_return", "(b) Ant"),
    ("halfcheetah_sanity", "(c) HalfCheetah"),
)

LABELS = {
    "happo": "HAPPO",
    "rhappo": "R-HAPPO",
}


def iqm(values: np.ndarray) -> float:
    values = np.sort(np.asarray(values, dtype=float))
    cut = int(0.25 * values.size)
    kept = values[cut : values.size - cut] if cut else values
    return float(np.mean(kept))


def endpoint_summary(raw: pd.DataFrame, *, reps: int, seed: int) -> pd.DataFrame:
    if "algo" in raw.columns:
        raw = raw.rename(columns={"algo": "variant", "return": "value"})
    scores = (
        raw.sort_values("step")
        .groupby(["variant", "seed"], as_index=False)
        .tail(10)
        .groupby(["variant", "seed"], as_index=False)["value"]
        .median()
    )
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []
    for variant in ("happo", "rhappo"):
        values = scores.loc[scores["variant"] == variant, "value"].to_numpy(float)
        indices = rng.integers(0, values.size, size=(reps, values.size))
        boot = np.apply_along_axis(iqm, 1, values[indices])
        rows.append(
            {
                "variant": variant,
                "n": values.size,
                "iqm": iqm(values),
                "ci_low": float(np.quantile(boot, 0.025)),
                "ci_high": float(np.quantile(boot, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def render(
    data_dir: Path,
    output_stem: Path,
    *,
    endpoint_output: Path,
) -> tuple[Path, Path]:
    configure_style()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=DOUBLE_COLUMN_THREE_PANEL,
        constrained_layout=True,
    )
    all_endpoint_rows: list[pd.DataFrame] = []

    for panel_index, ((stem, title), ax) in enumerate(zip(PANELS, axes)):
        curve = pd.read_csv(data_dir / f"{stem}_plot.csv")
        raw = pd.read_csv(data_dir / f"{stem}_raw.csv")
        if "algo" in curve.columns:
            curve = curve.rename(columns={"algo": "variant"})

        for variant, color, linestyle, linewidth in (
            ("happo", BLUE, "-", 2.2),
            ("rhappo", RED, (0, (4, 2)), 1.8),
        ):
            frame = curve[curve["variant"] == variant].sort_values("step")
            x = frame["step"].to_numpy(float) / 1e6
            center = frame["iqm"].to_numpy(float)
            low = frame["ci_low"].to_numpy(float)
            high = frame["ci_high"].to_numpy(float)
            ax.fill_between(x, low, high, color=color, alpha=0.12, linewidth=0)
            ax.plot(
                x,
                center,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                label=LABELS[variant],
            )

        style_axis(ax)
        ax.set_xlim(0.0, 10.0)
        ax.set_xticks((0, 2, 4, 6, 8, 10))
        ax.set_xlabel("Environment steps (M)")
        ax.set_title(title)
        if panel_index == 0:
            ax.set_ylabel("Episode-return IQM")
        legend = ax.legend(loc="upper left")
        artists = [legend]
        if stem == "halfcheetah_sanity":
            note = ax.text(
                0.96,
                0.08,
                "0 removable ratios",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=7.0,
                color="#5D6877",
            )
            artists.append(note)
        assert_artists_inside(fig, ax, artists)

        summary = endpoint_summary(raw, reps=20_000, seed=20_270_800 + panel_index)
        summary.insert(0, "task", stem)
        all_endpoint_rows.append(summary)

    endpoint_output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(all_endpoint_rows, ignore_index=True).to_csv(
        endpoint_output,
        index=False,
    )
    return save_figure(fig, output_stem)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs/figures/continuous_control_returns",
    )
    parser.add_argument(
        "--endpoint-output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "outputs/continuous_control_endpoint_summary.csv",
    )
    args = parser.parse_args()
    for path in render(
        args.data_dir,
        args.output_stem,
        endpoint_output=args.endpoint_output,
    ):
        print(path)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pool the two audited 27m_vs_30m cohorts and render the submission figure.

The primary display uses seeds 1--10. Cohort labels are retained in every
machine-readable output, and the two five-seed cohorts remain separately
reported in the supplement.
"""

from __future__ import annotations

import argparse
import json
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


ROOT = Path(__file__).resolve().parents[1]
PAPER_DATA = ROOT / "data"
DEFAULT_OUTPUT = ROOT / "outputs" / "recomputed_primary"
DEFAULT_FIGURE_DIR = ROOT / "outputs" / "figures"

EXPECTED_STEPS = 10_000_000
GRID_STEP = 100_000
ENDPOINT_BOOTSTRAP_REPS = 20_000
CURVE_BOOTSTRAP_REPS = 5_000
BOOTSTRAP_SEED = 20_270_729

METHOD_LABELS = {
    "happo": "HAPPO",
    "rhappo": "R-HAPPO",
    "clip_happo": "clip-HAPPO",
    "r_clip_happo": "R-clip-HAPPO",
    "a2po": "A2PO",
    "r_a2po": "R-A2PO",
}


def iqm(values: np.ndarray) -> float:
    values = np.sort(np.asarray(values, dtype=float).reshape(-1))
    if values.size == 0:
        raise ValueError("IQM input cannot be empty")
    cut = int(0.25 * values.size)
    kept = values[cut : values.size - cut] if cut else values
    return float(np.mean(kept))


def bootstrap_iqm(
    values: np.ndarray,
    *,
    reps: int,
    seed: int,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float).reshape(-1)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(reps, values.size))
    samples = np.sort(values[indices], axis=1)
    cut = int(0.25 * values.size)
    kept = samples[:, cut : values.size - cut] if cut else samples
    boot = np.mean(kept, axis=1)
    low, high = np.quantile(boot, (0.025, 0.975))
    return iqm(values), float(low), float(high)


def poi(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    differences = left[..., :, None] - right[..., None, :]
    return np.mean(
        (differences > 0.0) + 0.5 * (differences == 0.0),
        axis=(-2, -1),
    )


def bootstrap_poi(
    challenger: np.ndarray,
    reference: np.ndarray,
    *,
    reps: int,
    seed: int,
) -> tuple[float, float, float]:
    challenger = np.asarray(challenger, dtype=float).reshape(-1)
    reference = np.asarray(reference, dtype=float).reshape(-1)
    rng = np.random.default_rng(seed)
    left_indices = rng.integers(
        0, challenger.size, size=(reps, challenger.size)
    )
    right_indices = rng.integers(
        0, reference.size, size=(reps, reference.size)
    )
    boot = poi(challenger[left_indices], reference[right_indices])
    low, high = np.quantile(boot, (0.025, 0.975))
    return float(poi(challenger, reference)), float(low), float(high)


def collect_primary_endpoints() -> pd.DataFrame:
    original = pd.read_csv(
        PAPER_DATA / "traces" / "smac27m_happo_vs_rhappo_raw.csv"
    )
    original_map = {
        "happo_shuffle": "happo",
        "rhappo_shuffle": "rhappo",
    }
    original = original[original["variant"].isin(original_map)].copy()
    original["method"] = original["variant"].map(original_map)
    rows: list[dict[str, object]] = []
    for (method, seed), frame in original.groupby(["method", "seed"]):
        values = frame.sort_values("step")["value"].to_numpy(dtype=float)
        if values.size < 10:
            raise ValueError(f"{method} seed {seed} has fewer than 10 evaluations")
        rows.append(
            {
                "method": method,
                "seed": int(seed),
                "cohort": "original",
                "seed_last10_median": float(np.median(values[-10:])),
            }
        )

    confirmatory = pd.read_csv(PAPER_DATA / "matched_order_smac27m" / "per_seed.csv")
    confirmatory_map = {
        "happo_random_all": "happo",
        "rhappo_random_topo": "rhappo",
    }
    confirmatory = confirmatory[
        confirmatory["variant"].isin(confirmatory_map)
    ].copy()
    for row in confirmatory.itertuples(index=False):
        rows.append(
            {
                "method": confirmatory_map[row.variant],
                "seed": int(row.seed),
                "cohort": "confirmatory",
                "seed_last10_median": float(row.seed_last10_median),
            }
        )

    endpoints = pd.DataFrame(rows).sort_values(["method", "seed"]).reset_index(
        drop=True
    )
    for method in ("happo", "rhappo"):
        seeds = endpoints.loc[endpoints["method"] == method, "seed"].tolist()
        if seeds != list(range(1, 11)):
            raise ValueError(f"{method} seeds are {seeds}, expected 1--10")
    return endpoints


def summarize_primary(
    endpoints: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    by_method: dict[str, np.ndarray] = {}
    for index, method in enumerate(("happo", "rhappo")):
        values = endpoints.loc[
            endpoints["method"] == method, "seed_last10_median"
        ].to_numpy(dtype=float)
        by_method[method] = values
        center, low, high = bootstrap_iqm(
            values,
            reps=ENDPOINT_BOOTSTRAP_REPS,
            seed=BOOTSTRAP_SEED + index,
        )
        summary_rows.append(
            {
                "method": method,
                "n_seeds": values.size,
                "iqm": center,
                "ci_low": low,
                "ci_high": high,
            }
        )

    point, low, high = bootstrap_poi(
        by_method["rhappo"],
        by_method["happo"],
        reps=ENDPOINT_BOOTSTRAP_REPS,
        seed=BOOTSTRAP_SEED + 100,
    )
    poi_frame = pd.DataFrame(
        [
            {
                "reference_method": "happo",
                "challenger_method": "rhappo",
                "n_reference": len(by_method["happo"]),
                "n_challenger": len(by_method["rhappo"]),
                "probability_of_improvement": point,
                "ci_low": low,
                "ci_high": high,
            }
        ]
    )

    pivot = endpoints.pivot(
        index="seed", columns="method", values="seed_last10_median"
    ).reset_index()
    pivot["difference_rhappo_minus_happo"] = pivot["rhappo"] - pivot["happo"]
    differences = pivot["difference_rhappo_minus_happo"].to_numpy(dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED + 200)
    boot = differences[
        rng.integers(0, differences.size, size=(ENDPOINT_BOOTSTRAP_REPS, differences.size))
    ].mean(axis=1)
    diff_low, diff_high = np.quantile(boot, (0.025, 0.975))
    pivot["mean_paired_difference"] = float(np.mean(differences))
    pivot["mean_paired_ci_low"] = float(diff_low)
    pivot["mean_paired_ci_high"] = float(diff_high)
    pivot["positive_pairs"] = int(np.sum(differences > 0.0))
    return pd.DataFrame(summary_rows), poi_frame, pivot


def interpolate_series(
    steps: np.ndarray,
    values: np.ndarray,
    grid: np.ndarray,
    *,
    preserve_missing_prefix: bool,
) -> np.ndarray:
    order = np.argsort(steps)
    steps = np.asarray(steps[order], dtype=float)
    values = np.asarray(values[order], dtype=float)
    by_step = {}
    for step, value in zip(steps, values):
        if 0 <= step <= EXPECTED_STEPS:
            by_step[int(step)] = float(value)
    observed_steps = np.asarray(sorted(by_step), dtype=float)
    observed_values = np.asarray([by_step[int(step)] for step in observed_steps])
    if observed_steps.size == 0:
        raise ValueError("curve contains no valid points")
    interpolated = np.interp(grid, observed_steps, observed_values)
    if preserve_missing_prefix:
        interpolated[grid < observed_steps[0]] = np.nan
    if observed_steps[-1] < EXPECTED_STEPS:
        interpolated[grid > observed_steps[-1]] = observed_values[-1]
    return interpolated


def collect_primary_curves() -> pd.DataFrame:
    grid = np.arange(0, EXPECTED_STEPS + GRID_STEP, GRID_STEP, dtype=int)
    original = pd.read_csv(
        PAPER_DATA / "traces" / "smac27m_happo_vs_rhappo_raw.csv"
    )
    original_map = {
        "happo_shuffle": "happo",
        "rhappo_shuffle": "rhappo",
    }
    rows: list[dict[str, object]] = []
    for (variant, seed), frame in original.groupby(["variant", "seed"]):
        if variant not in original_map:
            continue
        values = interpolate_series(
            frame["step"].to_numpy(dtype=float),
            frame["value"].to_numpy(dtype=float),
            grid,
            preserve_missing_prefix=True,
        )
        rows.extend(
            {
                "method": original_map[variant],
                "seed": int(seed),
                "cohort": "original",
                "step": int(step),
                "eval_win_rate": float(value) if np.isfinite(value) else np.nan,
            }
            for step, value in zip(grid, values)
        )

    confirmatory = pd.read_csv(PAPER_DATA / "matched_order_smac27m" / "curves_raw.csv")
    confirmatory_map = {
        "happo_random_all": "happo",
        "rhappo_random_topo": "rhappo",
    }
    confirmatory = confirmatory[
        confirmatory["variant"].isin(confirmatory_map)
    ].copy()
    for row in confirmatory.itertuples(index=False):
        rows.append(
            {
                "method": confirmatory_map[row.variant],
                "seed": int(row.seed),
                "cohort": "confirmatory",
                "step": int(row.step),
                "eval_win_rate": float(row.eval_win_rate),
            }
        )
    return pd.DataFrame(rows).sort_values(["method", "seed", "step"])


def summarize_curves(
    curves: pd.DataFrame,
    *,
    method_order: tuple[str, ...],
    value_column: str,
    seed_offset: int,
) -> pd.DataFrame:
    rows = []
    for method_index, method in enumerate(method_order):
        subset = curves[curves["method"] == method]
        for step_index, (step, frame) in enumerate(subset.groupby("step")):
            values = frame[value_column].dropna().to_numpy(dtype=float)
            if values.size < 2:
                continue
            center, low, high = bootstrap_iqm(
                values,
                reps=CURVE_BOOTSTRAP_REPS,
                seed=BOOTSTRAP_SEED + seed_offset + 10_000 * method_index + step_index,
            )
            rows.append(
                {
                    "method": method,
                    "step": int(step),
                    "n_seeds": int(values.size),
                    "iqm": center,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(rows)


def collect_compatibility_curves(
    source: Path,
    *,
    variant_map: dict[str, str],
    cohort: str,
) -> pd.DataFrame:
    raw = pd.read_csv(source)
    grid = np.arange(0, EXPECTED_STEPS + GRID_STEP, GRID_STEP, dtype=int)
    rows: list[dict[str, object]] = []
    for (variant, seed), frame in raw.groupby(["variant", "seed"]):
        if variant not in variant_map:
            continue
        values = interpolate_series(
            frame["step"].to_numpy(dtype=float),
            frame["value"].to_numpy(dtype=float),
            grid,
            preserve_missing_prefix=True,
        )
        rows.extend(
            {
                "method": variant_map[variant],
                "seed": int(seed),
                "cohort": cohort,
                "step": int(step),
                "eval_win_rate": float(value) if np.isfinite(value) else np.nan,
            }
            for step, value in zip(grid, values)
        )
    return pd.DataFrame(rows).sort_values(["method", "seed", "step"])


def plot_panel(
    ax: plt.Axes,
    summary: pd.DataFrame,
    *,
    order: tuple[str, str],
    title: str,
) -> list:
    artists = []
    styles = {
        order[0]: (BLUE, "-", 1.9),
        order[1]: (RED, (0, (5, 2)), 2.1),
    }
    for method in order:
        frame = summary[summary["method"] == method].sort_values("step")
        x = frame["step"].to_numpy(dtype=float) / 1e6
        color, linestyle, linewidth = styles[method]
        ax.plot(
            x,
            frame["iqm"],
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            label=METHOD_LABELS[method],
        )
        ax.fill_between(
            x,
            frame["ci_low"],
            frame["ci_high"],
            color=color,
            alpha=0.14,
            linewidth=0,
        )
    style_axis(ax)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks((0, 2, 4, 6, 8, 10))
    ax.set_xlabel("Environment steps (M)")
    ax.set_title(title)
    legend = ax.legend(loc="upper left", handlelength=2.4)
    artists.append(legend)
    return artists


def render_figure(
    primary: pd.DataFrame,
    clip: pd.DataFrame,
    a2po: pd.DataFrame,
    destination: Path,
) -> tuple[Path, Path]:
    configure_style()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=DOUBLE_COLUMN_THREE_PANEL,
        sharey=True,
        constrained_layout=True,
    )
    artist_groups = [
        plot_panel(
            axes[0],
            primary,
            order=("happo", "rhappo"),
            title="(a) HAPPO",
        ),
        plot_panel(
            axes[1],
            clip,
            order=("clip_happo", "r_clip_happo"),
            title="(b) clip-HAPPO",
        ),
        plot_panel(
            axes[2],
            a2po,
            order=("a2po", "r_a2po"),
            title="(c) A2PO",
        ),
    ]
    axes[0].set_ylabel("Win-rate IQM")
    for ax, artists in zip(axes, artist_groups):
        assert_artists_inside(fig, ax, artists)
    return save_figure(fig, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)

    endpoints = collect_primary_endpoints()
    iqm_summary, poi_summary, paired = summarize_primary(endpoints)
    primary_curves = collect_primary_curves()
    primary_curve_summary = summarize_curves(
        primary_curves,
        method_order=("happo", "rhappo"),
        value_column="eval_win_rate",
        seed_offset=1_000,
    )

    clip_curves = collect_compatibility_curves(
        PAPER_DATA
        / "traces"
        / "smac27m_clip_happo_vs_r_clip_happo_raw.csv",
        variant_map={
            "clip_happo_shuffle": "clip_happo",
            "r_clip_happo_shuffle": "r_clip_happo",
        },
        cohort="compatibility_clip",
    )
    clip_curve_summary = summarize_curves(
        clip_curves,
        method_order=("clip_happo", "r_clip_happo"),
        value_column="eval_win_rate",
        seed_offset=2_000,
    )

    a2po_curves = collect_compatibility_curves(
        PAPER_DATA
        / "smac_a2po"
        / "smac27m_a2po_vs_r_a2po_official_current_raw.csv",
        variant_map={
            "a2po_semi_greedy": "a2po",
            "r_a2po_semi_greedy": "r_a2po",
        },
        cohort="compatibility_a2po_official_faithful",
    )
    a2po_curve_summary = summarize_curves(
        a2po_curves,
        method_order=("a2po", "r_a2po"),
        value_column="eval_win_rate",
        seed_offset=3_000,
    )

    endpoints.to_csv(output_dir / "per_seed.csv", index=False)
    iqm_summary.to_csv(output_dir / "iqm_summary.csv", index=False)
    poi_summary.to_csv(
        output_dir / "probability_of_improvement.csv", index=False
    )
    paired.to_csv(output_dir / "paired_differences.csv", index=False)
    primary_curves.to_csv(output_dir / "primary_curves_raw.csv", index=False)
    primary_curve_summary.to_csv(
        output_dir / "primary_curve_iqm.csv", index=False
    )
    clip_curves.to_csv(output_dir / "clip_curves_raw.csv", index=False)
    clip_curve_summary.to_csv(output_dir / "clip_curve_iqm.csv", index=False)
    a2po_curves.to_csv(output_dir / "a2po_curves_raw.csv", index=False)
    a2po_curve_summary.to_csv(output_dir / "a2po_curve_iqm.csv", index=False)

    protocol = {
        "created": "2026-07-29",
        "role": "secondary pooled descriptive analysis after the separately frozen confirmatory analysis passed",
        "primary_methods": ["happo", "rhappo"],
        "seeds": list(range(1, 11)),
        "cohorts": {
            "original": [1, 2, 3, 4, 5],
            "confirmatory": [6, 7, 8, 9, 10],
        },
        "seed_score": "median of final 10 evaluation win rates",
        "curve_grid_step": GRID_STEP,
        "curve_aggregation": "step-wise IQM without display smoothing",
        "missing_prefix": "preserved as missing; pooled HAPPO n=9 before 1.02M and n=10 thereafter",
        "tail_rule": "last observation carried to 10M, matching the frozen confirmatory curve protocol",
        "endpoint_bootstrap_reps": ENDPOINT_BOOTSTRAP_REPS,
        "curve_bootstrap_reps": CURVE_BOOTSTRAP_REPS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "poi": "all-pairs probability with independent run bootstrap and half credit for ties",
        "provenance_note": "cohort labels are retained; pooled results do not replace the separately frozen five-seed confirmatory report",
    }
    (output_dir / "analysis_protocol.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    figure_paths = render_figure(
        primary_curve_summary,
        clip_curve_summary,
        a2po_curve_summary,
        args.figure_dir / "smac27m_primary_and_compositions",
    )
    print(iqm_summary.to_string(index=False))
    print(poi_summary.to_string(index=False))
    print(paired[["seed", "difference_rhappo_minus_happo"]].to_string(index=False))
    for path in figure_paths:
        print(path)


if __name__ == "__main__":
    main()

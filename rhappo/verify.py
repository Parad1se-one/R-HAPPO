"""Verify paper scalar claims against the frozen anonymous CSV files."""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "data"
TOLERANCE = 5e-4


def load_rows(relative_path: str) -> list[dict[str, str]]:
    if not ROOT.is_dir():
        raise RuntimeError('Use the complete R-HAPPO source checkout and editable installation; '
            'archived numerical evidence is stored in the checkout data directory.')
    with (ROOT / relative_path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def select_row(relative_path: str, selector: dict[str, str]) -> dict[str, str]:
    matches = [
        row
        for row in load_rows(relative_path)
        if all(row.get(key) == value for key, value in selector.items())
    ]
    if len(matches) != 1:
        raise AssertionError(
            f"expected one row in {relative_path} for {selector}, got {len(matches)}"
        )
    return matches[0]


def check(
    label: str,
    relative_path: str,
    selector: dict[str, str],
    expected: dict[str, float],
) -> None:
    row = select_row(relative_path, selector)
    for column, target in expected.items():
        actual = float(row[column])
        if not math.isfinite(actual) or abs(actual - target) > TOLERANCE:
            raise AssertionError(
                f"{label}: {column}={actual:.6f}, expected {target:.6f}"
            )
    values = ", ".join(f"{key}={float(row[key]):.3f}" for key in expected)
    print(f"OK  {label}: {values}")


def clipping_counterexample_gradient(*, include_removed: bool, clipped: bool) -> float:
    """Enumerate the two-root counterexample reported in the main paper."""

    old_p1 = old_p2 = 0.8
    new_p1, new_p2 = 0.5, 0.3

    def ratio(action: int, new_probability: float, old_probability: float) -> float:
        numerator = new_probability if action else 1.0 - new_probability
        denominator = old_probability if action else 1.0 - old_probability
        return numerator / denominator

    def objective(candidate_p1: float) -> float:
        value = 0.0
        for action1, action2 in itertools.product((0, 1), repeat=2):
            probability = (
                (old_p1 if action1 else 1.0 - old_p1)
                * (old_p2 if action2 else 1.0 - old_p2)
            )
            advantage = action1 + 2.0 * action2 - (old_p1 + 2.0 * old_p2)
            current_ratio = ratio(action1, candidate_p1, old_p1)
            if clipped:
                clipped_ratio = min(max(current_ratio, 0.8), 1.2)
                current_term = min(
                    current_ratio * advantage, clipped_ratio * advantage
                )
            else:
                current_term = current_ratio * advantage
            removed_ratio = ratio(action2, new_p2, old_p2) if include_removed else 1.0
            value += probability * removed_ratio * current_term
        return value

    step = 1e-7
    return (objective(new_p1 + step) - objective(new_p1 - step)) / (2.0 * step)


def main() -> None:
    pooled_iqm_path = "primary_smac27m/iqm_summary.csv"
    for label, method, values in [
        (
            "pooled ten-seed 27m HAPPO",
            "happo",
            (.548628, .409096, .598476),
        ),
        (
            "pooled ten-seed 27m R-HAPPO",
            "rhappo",
            (.719309, .689583, .763720),
        ),
    ]:
        check(
            label,
            pooled_iqm_path,
            {"method": method, "n_seeds": "10"},
            {"iqm": values[0], "ci_low": values[1], "ci_high": values[2]},
        )

    check(
        "pooled ten-seed 27m probability of improvement",
        "primary_smac27m/probability_of_improvement.csv",
        {"reference_method": "happo", "challenger_method": "rhappo"},
        {
            "probability_of_improvement": .93,
            "ci_low": .76,
            "ci_high": 1.0,
        },
    )

    pooled_pairs = load_rows("primary_smac27m/paired_differences.csv")
    if len(pooled_pairs) != 10:
        raise AssertionError(
            f"pooled 27m paired endpoint count changed: {len(pooled_pairs)}"
        )
    first_pair = pooled_pairs[0]
    pooled_pair_targets = {
        "mean_paired_difference": .220152,
        "mean_paired_ci_low": .125546,
        "mean_paired_ci_high": .322745,
        "positive_pairs": 9.0,
    }
    for column, target in pooled_pair_targets.items():
        actual = float(first_pair[column])
        if abs(actual - target) > TOLERANCE:
            raise AssertionError(
                f"pooled 27m paired audit: {column}={actual:.6f}, "
                f"expected {target:.6f}"
            )
    positive_pairs = sum(
        float(row["difference_rhappo_minus_happo"]) > 0
        for row in pooled_pairs
    )
    if positive_pairs != 9:
        raise AssertionError(
            f"pooled 27m paired audit: positive_pairs={positive_pairs}, expected 9"
        )
    print(
        "OK  pooled ten-seed 27m paired audit: "
        "mean=0.220, CI=[0.126,0.323], positive_pairs=9/10"
    )

    iqm_path = "evaluation_protocol/iqm_summary.csv"
    poi_path = "evaluation_protocol/probability_of_improvement.csv"
    for label, group, method, values in [
        ("27m exploratory seeds 1-5 HAPPO", "smac_27m_main", "happo_shuffle", (.435366, .208333, .543191)),
        ("27m exploratory seeds 1-5 R-HAPPO", "smac_27m_main", "rhappo_shuffle", (.700000, .675000, .783333)),
        ("3s5z HAPPO", "smac_3s5z_main", "happo_shuffle", (.950203, .895833, .962500)),
        ("3s5z R-HAPPO", "smac_3s5z_main", "rhappo_shuffle", (.925000, .875000, .958333)),
        ("clip-HAPPO", "smac_27m_clip", "clip_happo_shuffle", (.716667, .670833, .745833)),
        ("R-clip-HAPPO", "smac_27m_clip", "r_clip_happo_shuffle", (.679167, .541667, .775000)),
    ]:
        check(
            label,
            iqm_path,
            {"group": group, "method": method},
            {"iqm": values[0], "iqm_ci_low": values[1], "iqm_ci_high": values[2]},
        )

    for label, group, value in [
        ("27m exploratory seeds 1-5 probability of improvement", "smac_27m_main", 1.0),
        ("3s5z probability of improvement", "smac_3s5z_main", .32),
        ("clip probability of improvement", "smac_27m_clip", .38),
    ]:
        check(label, poi_path, {"group": group}, {"probability_of_improvement": value})

    summary_checks = [
        (
            "3s5z_vs_3s6z HAPPO",
            "smac_3s5z_vs_3s6z/smac3s5z_vs_3s6z_happo_vs_rhappo_current_summary.csv",
            {"variant": "happo"},
            (.270833, .058333, .441667),
        ),
        (
            "3s5z_vs_3s6z R-HAPPO",
            "smac_3s5z_vs_3s6z/smac3s5z_vs_3s6z_happo_vs_rhappo_current_summary.csv",
            {"variant": "rhappo"},
            (.362500, .054167, .566667),
        ),
        (
            "MMM2 HAPPO",
            "smac_mmm2/smacMMM2_happo_vs_rhappo_current_summary.csv",
            {"variant": "happo"},
            (.755081, .729167, .821748),
        ),
        (
            "MMM2 R-HAPPO",
            "smac_mmm2/smacMMM2_happo_vs_rhappo_current_summary.csv",
            {"variant": "rhappo"},
            (.767683, .704088, .837500),
        ),
        (
            "A2PO official-faithful",
            "smac_a2po/smac27m_a2po_vs_r_a2po_official_current_summary.csv",
            {"variant": "a2po_semi_greedy"},
            (.864567, .619750, .932283),
        ),
        (
            "R-A2PO official-faithful",
            "smac_a2po/smac27m_a2po_vs_r_a2po_official_current_summary.csv",
            {"variant": "r_a2po_semi_greedy"},
            (.911467, .750000, .979200),
        ),
    ]
    for label, path, selector, values in summary_checks:
        check(
            label,
            path,
            selector,
            {"iqm": values[0], "ci_low": values[1], "ci_high": values[2]},
        )

    order_path = (
        "order_ablation/"
        "smac3s5z_vs_3s6z_order_ablation_current_summary.csv"
    )
    for variant, value in [
        ("happo", .270833),
        ("rhappo", .362500),
        ("rhappo_full_shuffle", .141667),
        ("rhappo_priority_desc", .087500),
    ]:
        check(f"order ablation {variant}", order_path, {"variant": variant}, {"iqm": value})

    compression_path = "traces/ant_compression_diagnostics_iqm.csv"
    for removed, metric, values in [
        ("2", "variance_ratio", (3.666046, 2.247525, 5.627808)),
        ("4", "variance_ratio", (6.215323, 4.629039, 17.113969)),
        ("6", "variance_ratio", (6.938557, 3.672074, 20.637028)),
        ("2", "ess_gain_pct", (3.121795, 2.317223, 4.335426)),
        ("4", "ess_gain_pct", (7.238734, 5.818187, 9.340699)),
        ("6", "ess_gain_pct", (9.787360, 7.704993, 12.456066)),
    ]:
        check(
            f"Ant {metric}, {removed} removed ratios",
            compression_path,
            {"removed_ratios": removed, "metric": metric},
            {"iqm": values[0], "ci_low": values[1], "ci_high": values[2]},
        )

    late_path = "traces/ant_compression_late50_diagnostics_iqm.csv"
    for removed, value in [("2", 3.092944), ("4", 6.348723), ("6", 9.428877)]:
        check(
            f"Ant late-50 variance sensitivity, {removed} removed ratios",
            late_path,
            {"removed_ratios": removed, "metric": "variance_ratio"},
            {"iqm": value},
        )

    forest_rows = load_rows("traces/exact_forest_scaling.csv")
    if max(float(row["absolute_objective_error"]) for row in forest_rows) > 1e-12:
        raise AssertionError("finite-action forest audit: objective equality failed")
    if abs(float(forest_rows[-1]["variance_ratio"]) - 49.270688) > TOLERANCE:
        raise AssertionError("finite-action forest audit: final variance ratio changed")
    dag_rows = load_rows("traces/exact_dag_boundary.csv")
    if abs(float(dag_rows[0]["relative_bias_pct"])) > 1e-12:
        raise AssertionError("finite-action DAG audit: zero-coupling bias is nonzero")
    if abs(float(dag_rows[-1]["relative_bias_pct"]) - 24.242424) > TOLERANCE:
        raise AssertionError("finite-action DAG audit: endpoint bias changed")
    print("OK  exact finite-action forest and DAG audit")

    gradient_checks = {
        "unclipped predecessor gradient": (True, False, 1.0),
        "unclipped ancestor gradient": (False, False, 1.0),
        "clipped predecessor gradient": (True, True, 1.98),
        "clipped ancestor gradient": (False, True, 1.28),
    }
    for label, (include_removed, clipped, expected) in gradient_checks.items():
        actual = clipping_counterexample_gradient(
            include_removed=include_removed, clipped=clipped
        )
        if abs(actual - expected) > TOLERANCE:
            raise AssertionError(f"{label}: {actual:.6f}, expected {expected:.6f}")
        print(f"OK  {label}: {actual:.3f}")

    for label, relative_path, expected in [
        (
            "learned RF-Tree-7",
            "learned_toy/tree7_20260713_110253/analysis/summary.json",
            {
                "happo_final": 3.74000015,
                "rhappo_final": 3.74547620,
                "paired_effect": 0.00357142,
                "probability": 0.545,
                "happo_surrogate_ratio": 0.99344377,
            },
        ),
        (
            "learned RF-Forest-2x7",
            "learned_toy/forest2x7_20260713_114841/analysis/summary.json",
            {
                "happo_final": 3.73035705,
                "rhappo_final": 3.74988085,
                "paired_effect": 0.01904758,
                "probability": 0.570,
                "happo_surrogate_ratio": 0.98516979,
            },
        ),
    ]:
        summary = json.loads((ROOT / relative_path).read_text(encoding="utf-8"))
        actual = {
            "happo_final": summary["methods"]["happo"]["final5_median_iqm_ci"][0],
            "rhappo_final": summary["methods"]["rhappo"]["final5_median_iqm_ci"][0],
            "paired_effect": summary["contrast"][
                "paired_rhappo_minus_happo_iqm_ci"
            ][0],
            "probability": summary["contrast"]["probability_rhappo_gt_happo_ci"][0],
            "happo_surrogate_ratio": summary["methods"]["happo"][
                "late_surrogate_variance_ratio_iqm_ci"
            ][0],
        }
        for key, target in expected.items():
            if abs(float(actual[key]) - target) > TOLERANCE:
                raise AssertionError(
                    f"{label}: {key}={actual[key]:.6f}, expected {target:.6f}"
                )
        print(f"OK  {label}: deterministic summary matches")

    confirmatory_iqm_path = "matched_order_smac27m/iqm_summary.csv"
    for label, variant, values in [
        ("frozen seeds 6-10 HAPPO/random-all", "happo_random_all", (.576728, .564228, .695833)),
        ("frozen seeds 6-10 HAPPO/random-topological", "happo_random_topo", (.573069, .448069, .743496)),
        ("frozen seeds 6-10 R-HAPPO/random-topological", "rhappo_random_topo", (.738618, .691667, .786077)),
    ]:
        check(
            label,
            confirmatory_iqm_path,
            {"variant": variant},
            {"iqm": values[0], "ci_low": values[1], "ci_high": values[2]},
        )

    confirmatory_poi_path = "matched_order_smac27m/probability_of_improvement.csv"
    for label, contrast, values in [
        ("confirmatory primary contrast", "confirmatory", (.88, .60, 1.00, .130122)),
        ("confirmatory factor contrast", "factor_reduction", (.82, .48, 1.00, .151768)),
        ("confirmatory scheduling contrast", "scheduling", (.46, .08, .84, -.021646)),
    ]:
        check(
            label,
            confirmatory_poi_path,
            {"contrast": contrast},
            {"probability_of_improvement": values[0], "ci_low": values[1], "ci_high": values[2], "mean_paired_difference": values[3]},
        )

    decision = json.loads((ROOT / "matched_order_smac27m/editorial_decision.json").read_text(encoding="utf-8"))
    if decision["category"] != "factor_supported":
        raise AssertionError(f"confirmatory editorial category changed: {decision['category']}")
    print("OK  confirmatory editorial category: factor_supported")

    print("All frozen scalar claims verified.")


if __name__ == "__main__":
    main()

"""Metrics used by R-HAPPO experiments."""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence

import numpy as np


def _to_vector(values: Sequence[float] | np.ndarray) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if vector.size == 0:
        raise ValueError("metric input cannot be empty")
    return vector


def ratio_variance(ratios: Sequence[float] | np.ndarray) -> float:
    return float(np.var(_to_vector(ratios)))


def ratio_mean(ratios: Sequence[float] | np.ndarray) -> float:
    return float(np.mean(_to_vector(ratios)))


def effective_sample_size(ratios: Sequence[float] | np.ndarray) -> float:
    weights = _to_vector(ratios)
    squared_sum = float(np.square(weights).sum())
    if squared_sum == 0.0:
        return 0.0
    return float(np.square(weights.sum()) / squared_sum)


def normalized_effective_sample_size(ratios: Sequence[float] | np.ndarray) -> float:
    weights = _to_vector(ratios)
    return float(effective_sample_size(weights) / weights.size)


def summarize_ratio_statistics(ratios: Sequence[float] | np.ndarray) -> Dict[str, float]:
    weights = _to_vector(ratios)
    return {
        "count": int(weights.size),
        "mean": ratio_mean(weights),
        "variance": ratio_variance(weights),
        "ess": effective_sample_size(weights),
        "normalized_ess": normalized_effective_sample_size(weights),
    }


def compare_ratio_statistics(
    happo_ratios: Sequence[float] | np.ndarray,
    ancestor_ratios: Sequence[float] | np.ndarray,
) -> Dict[str, float]:
    happo_stats = summarize_ratio_statistics(happo_ratios)
    ancestor_stats = summarize_ratio_statistics(ancestor_ratios)
    ancestor_var = ancestor_stats["variance"]
    happo_var = happo_stats["variance"]
    if ancestor_var == 0.0:
        variance_ratio = 1.0 if happo_var == 0.0 else float("inf")
    else:
        variance_ratio = happo_var / ancestor_var

    return {
        "happo_mean": happo_stats["mean"],
        "happo_variance": happo_stats["variance"],
        "happo_ess": happo_stats["ess"],
        "ancestor_mean": ancestor_stats["mean"],
        "ancestor_variance": ancestor_stats["variance"],
        "ancestor_ess": ancestor_stats["ess"],
        "variance_ratio": float(variance_ratio),
        "ess_ratio": float(
            happo_stats["ess"] / ancestor_stats["ess"]
            if ancestor_stats["ess"] not in (0.0, float("inf"))
            else np.inf
        ),
    }


def weighted_advantage_variance(
    ratios: Sequence[float] | np.ndarray,
    advantages: Sequence[float] | np.ndarray,
    active_mask: Sequence[float] | np.ndarray | None = None,
) -> float:
    weights = _to_vector(ratios)
    advantage_vector = _to_vector(advantages)
    if weights.size != advantage_vector.size:
        raise ValueError("ratios and advantages must have the same flattened size")
    weighted_advantages = weights * advantage_vector
    if active_mask is not None:
        mask = _to_vector(active_mask) > 0.0
        if mask.size != weighted_advantages.size:
            raise ValueError("active_mask must match weighted_advantages size")
        weighted_advantages = weighted_advantages[mask]
    if weighted_advantages.size == 0:
        return 0.0
    return float(np.var(weighted_advantages))


def compare_weighted_advantage_statistics(
    happo_ratios: Sequence[float] | np.ndarray,
    ancestor_ratios: Sequence[float] | np.ndarray,
    advantages: Sequence[float] | np.ndarray,
    active_mask: Sequence[float] | np.ndarray | None = None,
) -> Dict[str, float]:
    happo_var = weighted_advantage_variance(
        happo_ratios, advantages, active_mask=active_mask
    )
    ancestor_var = weighted_advantage_variance(
        ancestor_ratios, advantages, active_mask=active_mask
    )
    if ancestor_var == 0.0:
        variance_ratio = 1.0 if happo_var == 0.0 else float("inf")
    else:
        variance_ratio = happo_var / ancestor_var
    return {
        "happo_variance": happo_var,
        "ancestor_variance": ancestor_var,
        "variance_ratio": float(variance_ratio),
    }


def compare_clipped_surrogate_statistics(
    predecessor_factor: Sequence[float] | np.ndarray,
    ancestor_factor: Sequence[float] | np.ndarray,
    current_ratio: Sequence[float] | np.ndarray,
    advantages: Sequence[float] | np.ndarray,
    *,
    clip_param: float,
    active_mask: Sequence[float] | np.ndarray | None = None,
) -> Dict[str, float]:
    """Compare both factor choices on one post-update PPO rollout.

    This is a diagnostic of the implemented clipped joint-advantage surrogate,
    not an estimator of the ideal local-surrogate bias.
    """

    predecessor = _to_vector(predecessor_factor)
    ancestor = _to_vector(ancestor_factor)
    ratio = _to_vector(current_ratio)
    advantage = _to_vector(advantages)
    expected_size = predecessor.size
    if any(values.size != expected_size for values in (ancestor, ratio, advantage)):
        raise ValueError("surrogate diagnostic inputs must have matching sizes")
    if clip_param < 0.0:
        raise ValueError("clip_param must be nonnegative")

    if active_mask is None:
        mask = np.ones(expected_size, dtype=bool)
    else:
        active = _to_vector(active_mask)
        if active.size != expected_size:
            raise ValueError("active_mask must match surrogate diagnostic inputs")
        mask = active > 0.0
    if not np.any(mask):
        return {
            "count": 0.0,
            "predecessor_mean": 0.0,
            "ancestor_mean": 0.0,
            "mean_gap": 0.0,
            "mean_abs_sample_gap": 0.0,
            "predecessor_variance": 0.0,
            "ancestor_variance": 0.0,
            "variance_ratio": 1.0,
            "correlation": 1.0,
            "clip_fraction": 0.0,
        }

    ratio = ratio[mask]
    advantage = advantage[mask]
    unclipped = ratio * advantage
    clipped = np.clip(ratio, 1.0 - clip_param, 1.0 + clip_param) * advantage
    local_term = np.minimum(unclipped, clipped)
    predecessor_samples = predecessor[mask] * local_term
    ancestor_samples = ancestor[mask] * local_term
    predecessor_variance = float(np.var(predecessor_samples))
    ancestor_variance = float(np.var(ancestor_samples))
    if ancestor_variance == 0.0:
        variance_ratio = 1.0 if predecessor_variance == 0.0 else float("inf")
    else:
        variance_ratio = predecessor_variance / ancestor_variance

    if predecessor_variance == 0.0 or ancestor_variance == 0.0:
        correlation = 1.0 if np.allclose(predecessor_samples, ancestor_samples) else 0.0
    else:
        correlation = float(np.corrcoef(predecessor_samples, ancestor_samples)[0, 1])

    return {
        "count": float(local_term.size),
        "predecessor_mean": float(np.mean(predecessor_samples)),
        "ancestor_mean": float(np.mean(ancestor_samples)),
        "mean_gap": float(np.mean(ancestor_samples - predecessor_samples)),
        "mean_abs_sample_gap": float(
            np.mean(np.abs(ancestor_samples - predecessor_samples))
        ),
        "predecessor_variance": predecessor_variance,
        "ancestor_variance": ancestor_variance,
        "variance_ratio": float(variance_ratio),
        "correlation": correlation,
        "clip_fraction": float(
            np.mean((ratio < 1.0 - clip_param) | (ratio > 1.0 + clip_param))
        ),
    }


def finite_metric_dict(metrics: Mapping[str, float | int]) -> Dict[str, float]:
    """Return only finite scalar metrics for downstream tensorboard logging."""
    finite_metrics: Dict[str, float] = {}
    for key, value in metrics.items():
        scalar = float(value)
        if np.isfinite(scalar):
            finite_metrics[key] = scalar
    return finite_metrics


def sample_efficiency(curve: Sequence[float], threshold: float) -> int | None:
    for index, value in enumerate(curve):
        if value >= threshold:
            return index
    return None


def adaptation_speed(values: Sequence[float], target: float) -> int | None:
    return sample_efficiency(values, target)


def summarize_runs(metrics: Iterable[Mapping[str, float]]) -> Dict[str, float]:
    metrics = list(metrics)
    keys = sorted({key for metric in metrics for key in metric})
    summary: Dict[str, float] = {}
    for key in keys:
        values = np.asarray(
            [metric[key] for metric in metrics if key in metric], dtype=np.float64
        )
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std())
    return summary

"""Certificates for full-versus-restricted clipped PPO actor gradients.

Paper map
---------
This module evaluates the supplement's practical-gradient bound in Eq.
(``eq:gap``). ``ppo_clipping_event`` constructs the event
:math:`C_i` on which the current-agent PPO gradient is clipped. The certificate
reports the full-versus-restricted gradient gap and the advantage-estimation
and clipping terms in the bound. It is deliberately a diagnostic: Theorem
(``thm:rb``) applies to the ideal local estimator, whereas centralized GAE,
same-batch reuse, and clipping enter here as approximation terms.
"""

from __future__ import annotations

import numpy as np


def ppo_clipping_event(
    current_ratio: np.ndarray,
    advantage: np.ndarray,
    clip_epsilon: float,
) -> np.ndarray:
    """Return the event :math:`C_i` from supplement Eq. (``eq:gap``)."""

    ratio = np.asarray(current_ratio, dtype=float)
    adv = np.asarray(advantage, dtype=float)
    if ratio.shape != adv.shape:
        raise ValueError("current_ratio and advantage must have identical shapes")
    if clip_epsilon < 0.0:
        raise ValueError("clip_epsilon must be non-negative")
    return ((adv >= 0.0) & (ratio > 1.0 + clip_epsilon)) | (
        (adv < 0.0) & (ratio < 1.0 - clip_epsilon)
    )


def clipped_gradient_gap_certificate(
    *,
    removed_factor: np.ndarray,
    retained_factor: np.ndarray,
    current_ratio: np.ndarray,
    score: np.ndarray,
    exact_advantage: np.ndarray,
    estimated_advantage: np.ndarray,
    clip_epsilon: float,
    sample_weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute the supplement's gradient-gap bound on a finite sample law.

    ``removed_factor`` is the product U of ratios omitted by the restricted
    estimator and ``retained_factor`` is F. ``score`` contains current-policy
    log-score vectors, one per sample. The calculation treats the supplied
    normalized sample weights as the expectation law. ``l1_upper_bound`` is
    the direct decomposition in Eq. (``eq:gap``), while
    ``cauchy_upper_bound`` applies Cauchy--Schwarz to its measurable terms.
    """

    u = np.asarray(removed_factor, dtype=float).reshape(-1)
    f = np.asarray(retained_factor, dtype=float).reshape(-1)
    rho = np.asarray(current_ratio, dtype=float).reshape(-1)
    exact = np.asarray(exact_advantage, dtype=float).reshape(-1)
    estimated = np.asarray(estimated_advantage, dtype=float).reshape(-1)
    score_array = np.asarray(score, dtype=float)
    if score_array.ndim == 1:
        score_array = score_array[:, None]
    n_samples = u.size
    if not all(value.size == n_samples for value in (f, rho, exact, estimated)):
        raise ValueError("all scalar inputs must contain the same number of samples")
    if score_array.shape[0] != n_samples:
        raise ValueError("score must have one row per sample")
    if np.any(u < 0.0) or np.any(f < 0.0) or np.any(rho < 0.0):
        raise ValueError("importance-ratio factors must be non-negative")

    if sample_weights is None:
        weights = np.full(n_samples, 1.0 / n_samples, dtype=float)
    else:
        weights = np.asarray(sample_weights, dtype=float).reshape(-1)
        if weights.size != n_samples or np.any(weights < 0.0):
            raise ValueError("sample_weights must be non-negative and match samples")
        weight_sum = float(weights.sum())
        if weight_sum <= 0.0:
            raise ValueError("sample_weights must have positive mass")
        weights = weights / weight_sum

    # Supplement Eq. (eq:gap): the actor gradient is active only outside C_i.
    clipping = ppo_clipping_event(rho, estimated, clip_epsilon)
    active = (~clipping).astype(float)
    base = f[:, None] * rho[:, None] * score_array

    full_gradient = np.sum(
        weights[:, None] * u[:, None] * base * estimated[:, None] * active[:, None],
        axis=0,
    )
    restricted_gradient = np.sum(
        weights[:, None] * base * estimated[:, None] * active[:, None],
        axis=0,
    )
    # This residual vanishes under the exact local-advantage assumptions; it
    # remains explicit so graph or estimator misspecification is observable.
    exact_residual_vector = np.sum(
        weights[:, None] * (u - 1.0)[:, None] * base * exact[:, None],
        axis=0,
    )

    score_norm = np.linalg.norm(score_array, axis=1)
    k = np.abs(u - 1.0) * f * rho * score_norm
    # The other terms separate advantage-estimation error from clipping, as in
    # the practical-gap proposition.
    estimation_error = np.abs(estimated - exact)
    exact_residual = float(np.linalg.norm(exact_residual_vector))
    approximation_l1 = float(np.sum(weights * k * estimation_error))
    clipping_l1 = float(np.sum(weights * k * np.abs(estimated) * clipping))
    rmse = float(np.sqrt(np.sum(weights * np.square(estimated - exact))))
    k_second_moment = float(np.sum(weights * np.square(k)))
    k_adv_second_moment = float(
        np.sum(weights * np.square(k * estimated))
    )
    clipping_probability = float(np.sum(weights * clipping))

    return {
        "gradient_gap": float(np.linalg.norm(full_gradient - restricted_gradient)),
        "full_gradient_norm": float(np.linalg.norm(full_gradient)),
        "restricted_gradient_norm": float(np.linalg.norm(restricted_gradient)),
        "exact_unclipped_residual": exact_residual,
        "advantage_error_l1_term": approximation_l1,
        "clipping_l1_term": clipping_l1,
        "l1_upper_bound": exact_residual + approximation_l1 + clipping_l1,
        "advantage_rmse": rmse,
        "k_second_moment": k_second_moment,
        "k_advantage_second_moment": k_adv_second_moment,
        "clipping_probability": clipping_probability,
        "cauchy_upper_bound": exact_residual
        + np.sqrt(k_second_moment) * rmse
        + np.sqrt(k_adv_second_moment * clipping_probability),
    }

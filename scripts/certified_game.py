#!/usr/bin/env python3
"""Exact finite-horizon audit for the AAAI 2027 structural claims."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "outputs/certified_game"
NUM_AGENTS = 5
HORIZON = 3
GAMMA = 0.9
PARENTS = (None, 0, 0, 1, 2)
ANCESTORS = ((), (0,), (0,), (0, 1), (0, 2))
ORDER = (0, 1, 2, 3, 4)
TARGET_AGENT = 3


@dataclass(frozen=True)
class ExactGame:
    states: np.ndarray
    actions: np.ndarray
    old_theta: np.ndarray
    old_action_one_probs: np.ndarray
    old_joint_action_probs: np.ndarray
    transition: np.ndarray
    reward: np.ndarray
    q_values: np.ndarray
    values: np.ndarray
    state_distributions: np.ndarray


def binary_vectors(width: int) -> np.ndarray:
    return np.asarray(list(product((0, 1), repeat=width)), dtype=np.int8)


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def policy_action_one_probs(states: np.ndarray, theta: np.ndarray) -> np.ndarray:
    probabilities = np.zeros((len(states), NUM_AGENTS), dtype=np.float64)
    for agent in range(NUM_AGENTS):
        closure = (*ANCESTORS[agent], agent)
        signed_feature = np.mean(2.0 * states[:, closure] - 1.0, axis=1)
        probabilities[:, agent] = sigmoid(theta[agent] + 0.35 * signed_feature)
    return probabilities


def joint_action_probs(
    action_one_probs: np.ndarray,
    actions: np.ndarray,
) -> np.ndarray:
    selected = np.where(
        actions[None, :, :] == 1,
        action_one_probs[:, None, :],
        1.0 - action_one_probs[:, None, :],
    )
    return np.prod(selected, axis=2)


def build_transition(states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    transition = np.empty(
        (len(states), len(actions), len(states)), dtype=np.float64
    )
    for state_index, state in enumerate(states):
        for action_index, action in enumerate(actions):
            next_one_probs = np.empty(NUM_AGENTS, dtype=np.float64)
            for agent, parent in enumerate(PARENTS):
                if parent is None:
                    probability = 0.15 + 0.20 * state[agent] + 0.25 * action[agent]
                else:
                    probability = (
                        0.10
                        + 0.10 * state[agent]
                        + 0.15 * action[agent]
                        + 0.10 * state[parent]
                        + 0.15 * action[parent]
                    )
                next_one_probs[agent] = probability
            selected = np.where(
                states == 1,
                next_one_probs[None, :],
                1.0 - next_one_probs[None, :],
            )
            transition[state_index, action_index] = np.prod(selected, axis=1)
    return transition


def build_reward(states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    reward = np.zeros((len(states), len(actions)), dtype=np.float64)
    for state_index, state in enumerate(states):
        for action_index, action in enumerate(actions):
            local_total = 0.0
            for agent, parent in enumerate(PARENTS):
                signed_state = 2.0 * state[agent] - 1.0
                signed_action = 2.0 * action[agent] - 1.0
                local_reward = 0.20 * signed_state * signed_action
                if parent is None:
                    local_reward += 0.10 * signed_action
                else:
                    local_reward += 0.40 * (
                        1.0 if action[agent] == action[parent] else -1.0
                    )
                local_total += local_reward
            reward[state_index, action_index] = local_total
    return reward


def build_exact_game() -> ExactGame:
    states = binary_vectors(NUM_AGENTS)
    actions = binary_vectors(NUM_AGENTS)
    old_theta = np.asarray([-0.45, -0.20, 0.10, -0.05, 0.25], dtype=np.float64)
    old_probs = policy_action_one_probs(states, old_theta)
    old_joint_probs = joint_action_probs(old_probs, actions)
    transition = build_transition(states, actions)
    reward = build_reward(states, actions)

    q_values = np.zeros((HORIZON, len(states), len(actions)), dtype=np.float64)
    values = np.zeros((HORIZON + 1, len(states)), dtype=np.float64)
    for step in reversed(range(HORIZON)):
        future = np.einsum("sak,k->sa", transition, values[step + 1])
        q_values[step] = reward + GAMMA * future
        values[step] = np.sum(old_joint_probs * q_values[step], axis=1)

    initial_one_probs = np.asarray([0.35, 0.30, 0.40, 0.25, 0.45])
    initial_selected = np.where(
        states == 1,
        initial_one_probs[None, :],
        1.0 - initial_one_probs[None, :],
    )
    state_distributions = np.zeros((HORIZON, len(states)), dtype=np.float64)
    state_distributions[0] = np.prod(initial_selected, axis=1)
    for step in range(HORIZON - 1):
        state_distributions[step + 1] = np.einsum(
            "s,sa,sak->k",
            state_distributions[step],
            old_joint_probs,
            transition,
        )

    return ExactGame(
        states=states,
        actions=actions,
        old_theta=old_theta,
        old_action_one_probs=old_probs,
        old_joint_action_probs=old_joint_probs,
        transition=transition,
        reward=reward,
        q_values=q_values,
        values=values,
        state_distributions=state_distributions,
    )


def marginal_q(
    q_values: np.ndarray,
    old_action_one_probs: np.ndarray,
    actions: np.ndarray,
    revealed: tuple[int, ...],
) -> np.ndarray:
    result = np.empty_like(q_values)
    unrevealed = tuple(agent for agent in range(NUM_AGENTS) if agent not in revealed)
    for state_index in range(len(old_action_one_probs)):
        if unrevealed:
            selected = np.where(
                actions[:, unrevealed] == 1,
                old_action_one_probs[state_index, unrevealed],
                1.0 - old_action_one_probs[state_index, unrevealed],
            )
            conditional_weights = np.prod(selected, axis=1)
        else:
            conditional_weights = np.ones(len(actions), dtype=np.float64)
        for action_index, reference_action in enumerate(actions):
            if revealed:
                matches = np.all(
                    actions[:, revealed] == reference_action[list(revealed)], axis=1
                )
            else:
                matches = np.ones(len(actions), dtype=bool)
            result[state_index, action_index] = np.sum(
                conditional_weights[matches] * q_values[state_index, matches]
            )
    return result


def sequential_advantage(game: ExactGame, agent: int = TARGET_AGENT) -> np.ndarray:
    position = ORDER.index(agent)
    previous = ORDER[:position]
    current = ORDER[: position + 1]
    advantages = np.empty_like(game.q_values)
    for step in range(HORIZON):
        with_current = marginal_q(
            game.q_values[step],
            game.old_action_one_probs,
            game.actions,
            current,
        )
        without_current = marginal_q(
            game.q_values[step],
            game.old_action_one_probs,
            game.actions,
            previous,
        )
        advantages[step] = with_current - without_current
    return advantages


def policy_ratios(game: ExactGame, theta: np.ndarray) -> np.ndarray:
    new_probs = policy_action_one_probs(game.states, theta)
    old_probs = game.old_action_one_probs
    numerator = np.where(
        game.actions[None, :, :] == 1,
        new_probs[:, None, :],
        1.0 - new_probs[:, None, :],
    )
    denominator = np.where(
        game.actions[None, :, :] == 1,
        old_probs[:, None, :],
        1.0 - old_probs[:, None, :],
    )
    return numerator / denominator


def old_sampling_weights(game: ExactGame, step: int) -> np.ndarray:
    return (
        game.state_distributions[step, :, None]
        * game.old_joint_action_probs
        / HORIZON
    )


def surrogate_moments(
    game: ExactGame,
    advantages: np.ndarray,
    theta: np.ndarray,
    retained: tuple[int, ...],
    *,
    clip_param: float = 0.2,
) -> tuple[float, float]:
    ratios = policy_ratios(game, theta)
    factor = np.prod(ratios[:, :, retained], axis=2) if retained else 1.0
    current_ratio = ratios[:, :, TARGET_AGENT]
    samples = []
    weights = []
    for step in range(HORIZON):
        local = np.minimum(
            current_ratio * advantages[step],
            np.clip(current_ratio, 1.0 - clip_param, 1.0 + clip_param)
            * advantages[step],
        )
        samples.append(factor * local)
        weights.append(old_sampling_weights(game, step))
    sample_values = np.stack(samples)
    sample_weights = np.stack(weights)
    mean = float(np.sum(sample_weights * sample_values))
    variance = float(np.sum(sample_weights * np.square(sample_values - mean)))
    return mean, variance


def maximum_nonancestor_action_span(
    game: ExactGame,
    advantages: np.ndarray,
) -> float:
    spans = []
    nonancestor = 2
    for step in range(HORIZON):
        for state_index in range(len(game.states)):
            for root_action, parent_action, current_action in product((0, 1), repeat=3):
                values = []
                for nonancestor_action in (0, 1):
                    matches = (
                        (game.actions[:, 0] == root_action)
                        & (game.actions[:, 1] == parent_action)
                        & (game.actions[:, nonancestor] == nonancestor_action)
                        & (game.actions[:, TARGET_AGENT] == current_action)
                    )
                    values.append(float(np.mean(advantages[step, state_index, matches])))
                spans.append(abs(values[0] - values[1]))
    return max(spans)


def joint_surrogate_gradient(
    game: ExactGame,
    predecessor_theta: np.ndarray,
    retained: tuple[int, ...],
    *,
    clipped: bool,
    candidate_theta: float,
) -> float:
    joint_advantage = game.q_values - game.values[:-1, :, None]

    def objective(current_theta: float) -> float:
        theta = predecessor_theta.copy()
        theta[TARGET_AGENT] = current_theta
        ratios = policy_ratios(game, theta)
        factor = np.prod(ratios[:, :, retained], axis=2) if retained else 1.0
        current_ratio = ratios[:, :, TARGET_AGENT]
        total = 0.0
        for step in range(HORIZON):
            if clipped:
                current_term = np.minimum(
                    current_ratio * joint_advantage[step],
                    np.clip(current_ratio, 0.8, 1.2) * joint_advantage[step],
                )
            else:
                current_term = current_ratio * joint_advantage[step]
            total += float(
                np.sum(old_sampling_weights(game, step) * factor * current_term)
            )
        return total

    delta = 1e-6
    return (objective(candidate_theta + delta) - objective(candidate_theta - delta)) / (
        2.0 * delta
    )


def clipping_counterexample_gradient(*, include_removed: bool, clipped: bool) -> float:
    old_p1 = old_p2 = 0.8
    new_p1, new_p2 = 0.5, 0.3

    def ratio(action: int, new_probability: float, old_probability: float) -> float:
        return (new_probability if action else 1.0 - new_probability) / (
            old_probability if action else 1.0 - old_probability
        )

    def objective(candidate_p1: float) -> float:
        value = 0.0
        for action1, action2 in product((0, 1), repeat=2):
            probability = (
                (old_p1 if action1 else 1.0 - old_p1)
                * (old_p2 if action2 else 1.0 - old_p2)
            )
            advantage = action1 + 2.0 * action2 - (old_p1 + 2.0 * old_p2)
            current_ratio = ratio(action1, candidate_p1, old_p1)
            if clipped:
                current_term = min(
                    current_ratio * advantage,
                    np.clip(current_ratio, 0.8, 1.2) * advantage,
                )
            else:
                current_term = current_ratio * advantage
            removed_ratio = ratio(action2, new_p2, old_p2) if include_removed else 1.0
            value += probability * removed_ratio * current_term
        return value

    delta = 1e-7
    return (objective(new_p1 + delta) - objective(new_p1 - delta)) / (2.0 * delta)


def analyze(scales: np.ndarray | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    game = build_exact_game()
    advantages = sequential_advantage(game)
    invariance_span = maximum_nonancestor_action_span(game, advantages)
    shift = np.asarray([0.70, -0.55, 0.60, 0.50, -0.45])
    rows = []
    for scale in np.linspace(0.0, 1.0, 11) if scales is None else scales:
        theta = game.old_theta + float(scale) * shift
        pred_mean, pred_var = surrogate_moments(
            game, advantages, theta, retained=(0, 1, 2)
        )
        anc_mean, anc_var = surrogate_moments(
            game, advantages, theta, retained=(0, 1)
        )
        missing_mean, _ = surrogate_moments(
            game, advantages, theta, retained=(0,)
        )
        predecessor_theta = theta.copy()
        candidate_theta = float(theta[TARGET_AGENT])
        grad_pred = joint_surrogate_gradient(
            game,
            predecessor_theta,
            retained=(0, 1, 2),
            clipped=False,
            candidate_theta=candidate_theta,
        )
        grad_anc = joint_surrogate_gradient(
            game,
            predecessor_theta,
            retained=(0, 1),
            clipped=False,
            candidate_theta=candidate_theta,
        )
        rows.append(
            {
                "policy_shift_scale": float(scale),
                "predecessor_objective": pred_mean,
                "ancestor_objective": anc_mean,
                "local_objective_gap": anc_mean - pred_mean,
                "missing_true_ancestor_objective": missing_mean,
                "missing_true_ancestor_gap": missing_mean - pred_mean,
                "predecessor_variance": pred_var,
                "ancestor_variance": anc_var,
                "variance_ratio": pred_var / anc_var if anc_var > 0.0 else 1.0,
                "unclipped_joint_gradient_predecessor": grad_pred,
                "unclipped_joint_gradient_ancestor": grad_anc,
                "unclipped_joint_gradient_gap": grad_anc - grad_pred,
            }
        )
    frame = pd.DataFrame(rows)
    counterexample = {
        "unclipped_predecessor_gradient": clipping_counterexample_gradient(
            include_removed=True, clipped=False
        ),
        "unclipped_ancestor_gradient": clipping_counterexample_gradient(
            include_removed=False, clipped=False
        ),
        "clipped_predecessor_gradient": clipping_counterexample_gradient(
            include_removed=True, clipped=True
        ),
        "clipped_ancestor_gradient": clipping_counterexample_gradient(
            include_removed=False, clipped=True
        ),
        "maximum_nonancestor_action_span": invariance_span,
        "maximum_local_objective_gap": float(
            frame["local_objective_gap"].abs().max()
        ),
        "minimum_variance_ratio": float(frame["variance_ratio"].min()),
        "maximum_variance_ratio": float(frame["variance_ratio"].max()),
        "maximum_missing_true_ancestor_gap": float(
            frame["missing_true_ancestor_gap"].abs().max()
        ),
        "maximum_unclipped_joint_gradient_gap": float(
            frame["unclipped_joint_gradient_gap"].abs().max()
        ),
    }
    return frame, counterexample


def validate(frame: pd.DataFrame, summary: dict[str, float]) -> None:
    if summary["maximum_nonancestor_action_span"] > 1e-10:
        raise AssertionError("local advantage depends on a non-ancestor action")
    if frame["local_objective_gap"].abs().max() > 1e-10:
        raise AssertionError("ancestor and predecessor local objectives differ")
    if frame["variance_ratio"].min() < 1.0 - 1e-10:
        raise AssertionError("ancestor estimator has larger variance")
    if frame["unclipped_joint_gradient_gap"].abs().max() > 1e-7:
        raise AssertionError("unclipped joint gradients differ")
    if frame["missing_true_ancestor_gap"].abs().max() < 1e-4:
        raise AssertionError("removing a true ancestor produced no detectable gap")
    expected = {
        "unclipped_predecessor_gradient": 1.0,
        "unclipped_ancestor_gradient": 1.0,
        "clipped_predecessor_gradient": 1.98,
        "clipped_ancestor_gradient": 1.28,
    }
    for key, target in expected.items():
        if abs(summary[key] - target) > 1e-6:
            raise AssertionError(f"{key}={summary[key]:.8f}, expected {target}")


def render(frame: pd.DataFrame, output_dir: Path) -> Path:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 9,
            "axes.unicode_minus": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.15), constrained_layout=True)
    axes[0].plot(
        frame["policy_shift_scale"],
        frame["predecessor_objective"],
        color="#315B73",
        linewidth=2,
        label="Predecessor",
    )
    axes[0].plot(
        frame["policy_shift_scale"],
        frame["ancestor_objective"],
        color="#C15F3C",
        linewidth=1.5,
        linestyle="--",
        label="Ancestor",
    )
    axes[0].set_title("(a) Local objectives coincide")
    axes[0].set_ylabel("Expected surrogate")
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].plot(
        frame["policy_shift_scale"],
        frame["variance_ratio"],
        color="#C15F3C",
        linewidth=2,
    )
    axes[1].axhline(1.0, color="#666666", linestyle="--", linewidth=1)
    axes[1].set_title("(b) Rao--Blackwell gain")
    axes[1].set_ylabel(r"$\mathrm{Var}_{pred}/\mathrm{Var}_{anc}$")
    axes[2].plot(
        frame["policy_shift_scale"],
        frame["missing_true_ancestor_gap"].abs(),
        color="#8C6D31",
        linewidth=2,
    )
    axes[2].set_title("(c) Missing true ancestor")
    axes[2].set_ylabel("Absolute objective gap")
    for axis in axes:
        axis.set_xlabel("Policy-shift scale")
        axis.grid(alpha=0.25, linestyle="--")
    destination = output_dir / "certified_forest_markov_game.png"
    fig.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame, summary = analyze()
    validate(frame, summary)
    csv_path = args.output_dir / "certified_forest_markov_game.csv"
    json_path = args.output_dir / "certified_forest_markov_game_summary.json"
    frame.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    figure_path = render(frame, args.output_dir)
    print(csv_path)
    print(json_path)
    print(figure_path)


if __name__ == "__main__":
    main()

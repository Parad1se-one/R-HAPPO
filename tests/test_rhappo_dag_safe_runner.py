from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
torch = pytest.importorskip("torch", reason="Install rhappo[training] for runner tests")
pytest.importorskip("setproctitle", reason="Install rhappo[training] for runner tests")
from rhappo.integrations.harl.rhappo_runner import RHAPPOHARunner
from rhappo.utils.dag_utils import spec_from_edges


class _Buffer:
    def __init__(self) -> None:
        self.active_masks = np.ones((2, 1, 1), dtype=np.float32)
        self.factors: list[np.ndarray] = []

    def update_factor(self, factor: np.ndarray) -> None:
        self.factors.append(factor.copy())


class _Actor:
    clip_param = 0.2

    def train(self, *_args, **_kwargs):
        return {}


class _Critic:
    def train(self, *_args, **_kwargs):
        return {}


def test_train_uses_preceding_coparent_in_dag_safe_factor(tmp_path: Path):
    runner = RHAPPOHARunner.__new__(RHAPPOHARunner)
    runner.schedule_spec = spec_from_edges(
        3,
        [(0, 2), (1, 2)],
        topological_order=(0, 1, 2),
        allow_non_forest=True,
    )
    runner.num_agents = 3
    runner.algo_args = {
        "train": {"episode_length": 1, "n_rollout_threads": 1},
        "seed": {"seed": 7},
    }
    runner.env_args = {"scenario": "runner_dag_safe_smoke"}
    runner.state_type = "EP"
    runner.fixed_order = True
    runner.rhappo_order_strategy = "fixed"
    runner.factor_strategy = "dag_safe"
    runner.action_aggregation = "prod"
    runner.device = torch.device("cpu")
    runner.actor_buffer = [_Buffer() for _ in range(3)]
    runner.actor = [_Actor() for _ in range(3)]
    runner.critic = _Critic()
    runner.critic_buffer = object()
    runner.value_normalizer = None
    runner.variance_log_interval = 10_000
    runner.variance_output_path = tmp_path / "variance.csv"
    runner._total_env_steps = 0
    runner._last_variance_log_step = 0
    runner._latest_ratio_rows = []

    runner._compute_advantages = lambda: np.ones((1, 1, 1), dtype=np.float32)
    deltas = {0: 2.0, 1: 3.0, 2: 5.0}
    evaluations = defaultdict(int)

    def evaluate(agent_id: int) -> torch.Tensor:
        call = evaluations[agent_id]
        evaluations[agent_id] += 1
        value = 0.0 if call == 0 else float(np.log(deltas[agent_id]))
        return torch.tensor([[[value]]], dtype=torch.float32)

    runner._evaluate_action_log_probs = evaluate
    runner._log_ratio_row = lambda *args, **kwargs: defaultdict(float)

    runner.train()

    observed = [float(buffer.factors[0].item()) for buffer in runner.actor_buffer]
    assert np.allclose(observed, [1.0, 2.0, 6.0])
    assert observed[1] != 1.0  # agent 0 is a co-parent, not an ancestor of agent 1

"""Exercise the R-clip sweep and its real diagnostic signature without SC2."""
from collections import defaultdict
import random

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('setproctitle')

from rhappo.integrations.harl.r_clip_happo_runner import RClipHAPPOHARunner
from rhappo.utils.dag_utils import spec_from_edges


class Buffer:
    active_masks = np.ones((2, 1, 1), dtype=np.float32)

    def update_factor(self, factor):
        self.factor = factor.copy()


class Actor:
    clip_param = .2

    def train(self, *_args):
        return {}


class Critic:
    def train(self, *_args):
        return {'critic_called': True}


@pytest.mark.parametrize('fixed', [True, False])
def test_r_clip_completes_sweep_with_real_diagnostics(tmp_path, fixed):
    runner = RClipHAPPOHARunner.__new__(RClipHAPPOHARunner)
    runner.schedule_spec = spec_from_edges(3, [(0, 1), (0, 2)])
    runner.num_agents = 3
    runner.algo_args = {'train': {'episode_length': 1, 'n_rollout_threads': 1},
                        'seed': {'seed': 7}}
    runner.env_args = {'scenario': 'r_clip_regression'}
    runner.state_type = 'EP'
    runner.fixed_order = fixed
    runner.rhappo_order_strategy = 'fixed' if fixed else 'random_topo'
    runner.factor_strategy = 'ancestor'
    runner.order_seed = 1000010
    runner._order_rng = random.Random(runner.order_seed)
    runner.action_aggregation = 'prod'
    runner.device = torch.device('cpu')
    runner.actor_buffer = [Buffer() for _ in range(3)]
    runner.actor = [Actor() for _ in range(3)]
    runner.critic = Critic()
    runner.critic_buffer = object()
    runner.value_normalizer = None
    runner.variance_log_interval = 1
    runner.variance_output_path = tmp_path / 'diagnostics.csv'
    runner._total_env_steps = runner._last_variance_log_step = 0
    runner._compute_advantages = lambda: np.ones((1, 1, 1), dtype=np.float32)
    calls = defaultdict(int)
    delta = {0: .5, 1: .8, 2: 1.5}

    def evaluate(agent):
        calls[agent] += 1
        value = 0.0 if calls[agent] % 2 else np.log(delta[agent])
        return torch.tensor([[[value]]], dtype=torch.float32)

    runner._evaluate_action_log_probs = evaluate
    info, critic = runner.train()
    assert len(info) == 3 and critic['critic_called']
    assert runner._total_env_steps == 1
    assert np.allclose([b.factor.item() for b in runner.actor_buffer], [1, .5, .5])
    rows = {r['agent']: r for r in runner._latest_ratio_rows}
    assert [rows[i]['cond_set_size_restricted'] for i in range(3)] == [0, 1, 1]
    assert all(r['baseline_algo'] == 'clip_happo' for r in rows.values())
    assert all(r['actor_update_seconds'] >= 0 for r in rows.values())
    assert runner.variance_output_path.exists()

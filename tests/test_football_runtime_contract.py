"""Archived scientific fields reach GRF's actual config paths and receipts."""
from copy import deepcopy
import io
import json

import pytest

from rhappo.experiments import football
from rhappo.registry import plan


def template():
    return {'distributed': {}, 'framework': {'stopper': {'kwargs': {}}},
        'rollout_manager': {'worker': {'envs': [{'scenario_config': {}}]}},
        'evaluation_manager': {}, 'training_manager': {'trainer': {'distributed': {'resources': {}}}},
        'data_server': {'table_cfg': {'rate_limiter_cfg': {}}},
        'populations': [{'algorithm': {'custom_config': {}, 'policy_init_cfg': {}}}]}


@pytest.mark.parametrize('method', ['happo', 'rhappo', 'mappo'])
def test_grf_consumes_archived_optimizer_and_model(tmp_path, monkeypatch, method):
    monkeypatch.setattr(football, 'load_grf_template_config', lambda *args: template())
    monkeypatch.setattr(football, 'grf_results_root', lambda: tmp_path)
    monkeypatch.setattr(football, '_find_free_port', lambda: 12345)
    record = plan('football', method, 1)['configuration']['scientific_configuration']
    record = deepcopy(record)
    record['optimizer']['actor_lr'] = .00123
    cfg, snapshot = football.configure_grf_config(task='academy_counterattack_hard',
        algo_name=method, update_order='shuffle' if method != 'mappo' else None,
        seed=1, total_env_steps=5000000, num_workers=16, num_eval_rollouts=20,
        eval_interval_steps=102400, save_interval_steps=500000, cuda=False,
        experiment_name_prefix='test', results_subdir='test', resolved_scientific=record)
    algorithm = cfg['populations'][0]['algorithm']
    assert algorithm['model_config'] == record['model_config']
    assert algorithm['custom_config'] == record['algorithm_config']
    assert 'params' not in algorithm
    trainer = cfg['training_manager']['trainer']
    assert {k:v for k,v in trainer.items() if k != 'distributed'} == record['optimizer']
    assert trainer['distributed']['resources']['num_gpus'] == 0
    assert cfg['rollout_manager']['worker']['envs'][0]['scenario_config'] == record['scenario']
    assert snapshot['config'] == cfg


@pytest.mark.parametrize('observed,completed', [(6400, False), (5004800, True)])
def test_grf_early_exit_cannot_claim_full_budget(tmp_path, monkeypatch, observed, completed):
    class Child:
        stdout = io.StringIO(f'Rollout 1, Global Step {observed}\n')
        pid = 12345
        def poll(self): return 0
        def wait(self, timeout): return 0
    monkeypatch.setattr(football, 'ensure_grf_marl_on_path', lambda: None)
    monkeypatch.setattr(football, 'grf_marl_root', lambda: tmp_path)
    monkeypatch.setattr(football.subprocess, 'Popen', lambda *args, **kwargs: Child())
    progress_path = tmp_path/'progress.json'
    kwargs = dict(config_path=tmp_path/'config.yaml', live_progress_path=progress_path,
        total_env_steps=5004800, max_rollout_epochs=782)
    if completed:
        result = football._run_grf_child(**kwargs)
        assert result['step'] == observed
    else:
        with pytest.raises(RuntimeError, match='before observed step budget'):
            football._run_grf_child(**kwargs)
    saved = json.loads(progress_path.read_text())
    assert saved['step'] == observed
    assert saved['state'] == ('done' if completed else 'failed')

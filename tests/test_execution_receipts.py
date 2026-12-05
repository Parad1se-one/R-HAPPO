"""Backend orchestration contracts; simulator construction is stubbed."""
from copy import deepcopy
import json
import os
import sys
from types import SimpleNamespace

import pytest

from rhappo import cli
from rhappo.registry import plan


@pytest.mark.parametrize('name,method,seed', [
    ('coparent', 'dag_safe', 41001), ('football', 'rhappo', 1),
    ('smac27m_a2po', 'r_a2po', 1)])
@pytest.mark.parametrize('failure', [None, RuntimeError, KeyboardInterrupt])
def test_backend_records_state_and_consumed_configuration(tmp_path, monkeypatch, name, method, seed, failure):
    from rhappo.envs import grf, smac
    from rhappo.experiments import football
    from rhappo.studies import learning
    monkeypatch.setattr(grf, 'precheck_grf_task', lambda _: {'stub': True})
    monkeypatch.setattr(smac, 'precheck_smac_task', lambda _: {'stub': True})
    payload = plan(name, method, seed)
    received = []

    def result(configuration):
        received.append(deepcopy(configuration))
        if failure: raise failure('injected backend failure')

    def controlled(*args, **kwargs):
        result(kwargs['configuration'])
        return {'steps': 200000}, []

    def grf_run(**kwargs):
        result(kwargs['resolved_scientific'])
        return {'rhappo_shuffle': {'actual_steps': 5004800}}

    def a2po(configuration, method, output):
        result(configuration)
        return 10000000, 'stub_test_only'

    monkeypatch.setattr(learning, 'run', controlled)
    monkeypatch.setattr(football, 'run_suite', grf_run)
    monkeypatch.setitem(sys.modules, 'rhappo.integrations.a2po_official.smac_runner',
        SimpleNamespace(run_resolved_a2po_smac=a2po))
    output = tmp_path/'run'
    monkeypatch.setenv('RHAPPO_RESULTS_DIR', 'previous_value')
    if failure:
        with pytest.raises(failure): cli.execute(payload, output)
    else:
        cli.execute(payload, output)
    state = json.loads((output/'run_state.json').read_text())
    expected = 'completed' if failure is None else 'interrupted' if failure is KeyboardInterrupt else 'failed'
    assert state['status'] == expected
    assert (output/'completion.json').exists() == (failure is None)
    assert (output/'resolved_run.json').exists()
    assert os.environ['RHAPPO_RESULTS_DIR'] == 'previous_value'
    effective = json.loads((output/'effective_configuration.json').read_text())
    key = 'controlled' if name == 'coparent' else 'scientific_configuration' if name == 'football' else None
    assert received == [effective[key] if key else effective]
    assert state['effective_configuration_sha256'] == cli.hashlib.sha256(
        json.dumps(effective, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def test_frozen_happo_dispatches_recorded_order_stream(tmp_path, monkeypatch):
    pytest.importorskip('torch'); pytest.importorskip('setproctitle')
    from rhappo.envs import smac
    from rhappo.integrations.harl import rhappo_runner
    monkeypatch.setattr(smac, 'precheck_smac_task', lambda _: {'stub': True})
    received = []

    class Runner:
        def __init__(self, main, algo, env, **kwargs):
            received.append((algo, kwargs))
        def run(self): pass
        def close(self): pass

    monkeypatch.setattr(rhappo_runner, 'RHAPPOHARunner', Runner)
    payload = plan('smac27m', 'happo', 6)
    cli.execute(payload, tmp_path/'run')
    algo, kwargs = received[0]
    assert kwargs['factor_strategy'] == 'predecessor'
    assert algo['algo']['rhappo_order_strategy'] == 'random_all'
    assert algo['algo']['rhappo_order_seed'] == 1000009


def test_controlled_consumes_nondefault_serialized_config(tmp_path):
    from dataclasses import asdict
    from rhappo.studies.coparent.tabular_ppo import Config
    from rhappo.studies.learning import run
    cfg = asdict(Config(updates=1, lr=.00123))
    record, _ = run('coparent', 41001, 'dag_safe', .8, 1, tmp_path/'run', configuration=cfg)
    assert record['config'] == cfg
    assert record['steps'] == 2000

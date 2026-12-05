"""Native-win metric contract for the supplementary football experiment."""
import csv

import pytest

from rhappo.experiments import football
from rhappo.registry import plan


def test_method_specific_epoch_counts_match_archived_configurations():
    for method in ['happo','rhappo','mappo']:
        p=plan('football',method,1)
        assert p['experiment']['actor_epochs']==p['configuration']['scientific_configuration']['algorithm_config']['ppo_epoch']


def test_zero_native_win_rates_are_retained(tmp_path,monkeypatch):
    def extract(run_dir,tags):
        return [(102400,0.0),(204800,0.0)] if tags==("win",) else []
    monkeypatch.setattr(football,"_extract_event_series",extract)
    _,path,summary=football.normalize_grf_run(run_dir=tmp_path,out_dir=tmp_path,variant="happo_shuffle",seed=1,
        effective_total_env_steps=5004800,elapsed_seconds=1.0)
    rows=list(csv.DictReader(path.open()))
    assert all(float(r["eval_win_rate"])==0.0 for r in rows)
    assert summary["final_eval_win_rate"]==0.0


def test_missing_win_tag_rejects_score_proxy(tmp_path,monkeypatch):
    monkeypatch.setattr(football,"_extract_event_series",lambda run_dir,tags: [(1,.9)] if tags==("score",) else [])
    with pytest.raises(ValueError,match="Native GRF win series"):
        football.normalize_grf_run(run_dir=tmp_path,out_dir=tmp_path,variant="happo_shuffle",seed=1,
            effective_total_env_steps=5004800,elapsed_seconds=1.)


def test_nonfinite_win_rate_is_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(football,"_extract_event_series",lambda *args: [(1,float("nan"))])
    with pytest.raises(ValueError,match="finite"):
        football.normalize_grf_run(run_dir=tmp_path,out_dir=tmp_path,variant="rhappo_shuffle",seed=1,
            effective_total_env_steps=5004800,elapsed_seconds=1.)

"""Public naming, paper scope, effective settings, and source invariants."""
import json
from pathlib import Path

import pytest

from rhappo.registry import ROOT, plan, registry, resolve
from rhappo.cli import bind_output


def test_public_namespace_and_configuration_names():
    from rhappo.algorithms import RHAPPOConfig, build_rhappo_run_kwargs
    from rhappo import algorithms
    assert not (ROOT / 'forest_happo').exists()
    assert not hasattr(algorithms, 'AncHappoConfig')
    assert not hasattr(algorithms, 'build_anc_happo_run_kwargs')
    graph = ROOT / 'rhappo/configs/dags/ant_8_agent_a.yaml'
    config = RHAPPOConfig(graph, 1234, 'outputs/ratios.csv')
    assert config.to_runner_kwargs() == build_rhappo_run_kwargs(graph, 1234, 'outputs/ratios.csv')
    assert config.load_spec().num_agents == 8


def test_paper_identity():
    data = registry()
    assert data["method"] == "R-HAPPO"
    assert data["full_name"] == "Rooted-Forest Heterogeneous-Agent Proximal Policy Optimization"


@pytest.mark.parametrize("name", registry()["experiments"])
def test_all_experiments_resolve_and_bind_existing_evidence(name):
    cfg = resolve(name)
    assert cfg["budget"] > 0 and len(set(cfg["seeds"])) == len(cfg["seeds"])
    assert (ROOT/cfg["data"]).exists()
    for method in cfg["methods"]:
        payload = plan(name,method,cfg["seeds"][0])
        assert len(payload["configuration_sha256"]) == 64


@pytest.mark.parametrize("name", ["smac27m","smac3s5z","smac3s5z_vs_3s6z","smac_mmm2"])
def test_smac_settings_match_resolved_configuration(name):
    cfg = resolve(name)
    for method in ["happo","rhappo"]:
        settings = plan(name,method,cfg["seeds"][0])["configuration"]["algo_args"]
        assert settings["train"]["num_env_steps"] == cfg["budget"]
        assert settings["train"]["episode_length"] == cfg["rollout_length"]
        assert settings["train"]["n_rollout_threads"] == cfg["threads"]
        assert settings["algo"]["gamma"] == cfg["gamma"]
        assert settings["algo"]["clip_param"] == cfg["clip"]


def test_cohort_protocols_are_explicit():
    assert plan("smac27m","happo",1)["experiment"]["methods"]["happo"] == "shuffle"
    assert plan("smac27m","happo",6)["experiment"]["methods"]["happo"] == "random_all"
    assert "cohorts" not in resolve("smac3s5z")


def test_unified_profile_has_separate_result_identity():
    a=plan("walker2d","rhappo",1,profile="unified")
    b=plan("smac3s5z","rhappo",1,profile="unified")
    for key in ["gamma","clip","threads","rollout_length","budget"]:
        assert a["experiment"][key] == b["experiment"][key]
    assert a["experiment"]["result_status"] == "new_replication_no_stored_result"
    assert resolve("walker2d")["gamma"] == .99


def test_invalid_seed_and_method_are_rejected():
    with pytest.raises(ValueError): plan("smac27m","rhappo",99)
    with pytest.raises(ValueError): plan("smac27m","full",1)


def test_coupling_is_part_of_the_experiment_identity():
    a=plan("coparent","dag_safe",41001,coupling=.8)
    b=plan("coparent","dag_safe",41001,coupling=.4)
    assert a["configuration_sha256"] != b["configuration_sha256"]


def test_output_binding_records_the_actual_logger_location(tmp_path):
    before=plan('smac27m','rhappo',1)
    bound=bind_output(before,tmp_path/'new_run')
    assert bound['configuration']['algo_args']['logger']['log_dir']==str(tmp_path/'new_run')
    assert bound['configuration_sha256']==bind_output(bound,tmp_path/'new_run')['configuration_sha256']


def test_no_legacy_namespace_in_active_code():
    for path in (ROOT/"rhappo").rglob("*.py"):
        assert "forest_happo" not in path.read_text(), path


def test_graph_error_arms_match_trainer():
    from rhappo.studies.graph_errors.core import ARMS
    assert set(resolve("graph_errors")["methods"]) == set(ARMS)


"""Simulator-free checks of the portable adapter and structural controls."""
from rhappo.studies.learning import run
from rhappo.studies.graph_errors.core import MASKS


def test_added_edges_recover_full():
    assert MASKS['full']==MASKS['add_two']


def test_forest_learning_control(tmp_path):
    a,ad=run('coparent',90001,'ancestor',0.,2,tmp_path/'a')
    b,bd=run('coparent',90001,'dag_safe',0.,2,tmp_path/'b')
    assert ad==bd
    assert a['endpoint_mean_last5']==b['endpoint_mean_last5']


def test_supergraph_learning_control(tmp_path):
    a,ad=run('graph_errors',90001,'full',.8,2,tmp_path/'a')
    b,bd=run('graph_errors',90001,'add_two',.8,2,tmp_path/'b')
    assert ad==bd
    assert a['endpoint_mean_last5']==b['endpoint_mean_last5']


def test_no_overwrite(tmp_path):
    import pytest
    with pytest.raises(FileExistsError):
        run('coparent',90001,'full',.8,2,tmp_path)

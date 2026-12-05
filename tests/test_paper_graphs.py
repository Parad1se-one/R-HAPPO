"""Validate the actual graph YAMLs behind Tables 1 and 6."""
import random

import pytest

from rhappo.envs.smac import get_smac_task
from rhappo.envs.ma_mujoco import get_mamujoco_task
from rhappo.utils.dag_utils import sample_topological_order
from rhappo.studies.mainmap.count_mask import masks_for_order


@pytest.mark.parametrize("task,partition,agents,retained",[
    ("27m_vs_30m","3x9_balanced",27,48),
    ("27m_vs_30m","3x9_deep",27,108),
    ("27m_vs_30m","3x9_wide",27,24),
    ("3s5z","three_team_command",8,11),
    ("3s5z_vs_3s6z","three_team_command",8,11),
    ("mmm2","role_command",10,15),
])
def test_paper_smac_graphs(task,partition,agents,retained):
    spec=get_smac_task(task,partition=partition).load_schedule()
    assert spec.num_agents==agents
    assert sum(map(len,spec.ancestors))==retained
    assert sum(map(len,spec.predecessors))==agents*(agents-1)//2


@pytest.mark.parametrize("task,retained",[("ant",4),("walker2d",13),("halfcheetah",15)])
def test_paper_mujoco_graphs(task,retained):
    spec=get_mamujoco_task(task).load_schedule()
    assert sum(map(len,spec.ancestors))==retained


def test_mainmap_count_matched_control_uses_the_real_27_agent_graph():
    spec=get_smac_task().load_schedule()
    rng=random.Random(1000014)
    for sweep in range(25):
        order=sample_topological_order(spec.adjacency,rng=rng)
        semantic=masks_for_order(order,spec.ancestors,arm="semantic",mask_seed=2000014,sweep=sweep)
        random_mask=masks_for_order(order,spec.ancestors,arm="random",mask_seed=2000014,sweep=sweep)
        assert sum(map(len,semantic.values()))==48
        assert {i:len(mask)for i,mask in semantic.items()}=={i:len(mask)for i,mask in random_mask.items()}

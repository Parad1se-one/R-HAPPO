import hashlib
import json

import numpy as np
import pytest

torch=pytest.importorskip("torch",reason="Install rhappo[training] for football factor tests")

from rhappo.registry import ROOT
from rhappo.envs.grf import get_grf_task
from rhappo.integrations.grf_marl.rhappo_support import build_rhappo_other_agent_prod_imp_weights


def test_selected_football_source_overlay_is_pinned_and_intact():
    receipt=json.loads((ROOT/"provenance/football_runtime.json").read_text())
    assert receipt["commit"]=="6cf67a509dc204f5f413adaa57619652580c80f1"
    assert len(receipt["base_files"])==3 and len(receipt["overlays"])==1
    for row in receipt["overlays"]:
        path=ROOT/"external/GRF_MARL_overlay"/row["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"]
        assert "forest_happo" not in path.read_text()


def test_football_factor_matches_an_independent_ancestor_product():
    spec=get_grf_task().load_schedule()
    assert spec.num_agents==10 and sum(map(len,spec.ancestors))==20
    ratios=np.random.default_rng(43141).uniform(.6,1.4,(3,10,1)).astype(np.float32)
    actual=build_rhappo_other_agent_prod_imp_weights(torch.tensor(ratios),schedule=spec,agent_ids=None)
    expected=np.array([[np.prod(ratios[b,list(spec.ancestors[i]),0]) for i in range(10)]for b in range(3)],dtype=np.float32).reshape(-1,1)
    np.testing.assert_allclose(actual.numpy(),expected,rtol=1e-6)

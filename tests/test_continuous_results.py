"""Reconstruct the six published continuous-control endpoints and intervals."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location("continuous_reproduction",ROOT/"scripts/reproduce_continuous.py")
MODULE=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize("index,stem",list(enumerate(["walker2d_main","ant_return","halfcheetah_sanity"])))
def test_continuous_endpoints_and_cis_reconstruct_the_paper(index,stem):
    source=pd.read_csv(ROOT/"data/traces"/f"{stem}_raw.csv")
    actual=MODULE.endpoint_summary(source,reps=20000,seed=20270800+index)
    stored=pd.read_csv(ROOT/"data/continuous_control_endpoint_summary.csv")
    expected=stored[stored.task==stem].set_index("variant")
    for _,row in actual.iterrows():
        ref=expected.loc[row["variant"]]
        np.testing.assert_allclose(row[["iqm","ci_low","ci_high"]].to_numpy(float),
                                   ref[["iqm","ci_low","ci_high"]].to_numpy(float),rtol=1e-12)


def test_zero_removal_control_raw_trajectories_match():
    frame=pd.read_csv(ROOT/"data/traces/halfcheetah_sanity_raw.csv")
    values=frame.pivot(index=["seed","step"],columns="variant",values="value")
    assert values["happo"].equals(values["rhappo"])

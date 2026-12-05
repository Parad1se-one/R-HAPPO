import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "exact_enumeration.py"
SPEC = importlib.util.spec_from_file_location("aaai_exactness_study", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
dag_boundary = MODULE.dag_boundary
forest_scaling = MODULE.forest_scaling


def test_forest_exact_marginalization_and_variance_reduction():
    frame = forest_scaling(max_removed=8)
    assert frame["absolute_objective_error"].max() < 1e-12
    assert (frame["variance_ratio"] >= 1.0).all()
    assert frame["variance_ratio"].is_monotonic_increasing


def test_arbitrary_dag_safe_mask_keeps_coparent_and_removes_nuisance():
    frame = dag_boundary(max_coupling=0.8, points=9)
    assert frame["dag_safe_absolute_error"].max() < 1e-12
    assert (frame["full_to_dag_safe_variance_ratio"] > 1.0).all()
    assert frame.iloc[0]["absolute_bias"] < 1e-12
    assert frame.iloc[-1]["absolute_bias"] > 0.0
    assert frame["absolute_bias"].is_monotonic_increasing

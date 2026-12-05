import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "audit_dag.py"
SPEC = importlib.util.spec_from_file_location("aaai_dag_exhaustive_audit", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
run_audit = MODULE.run_audit


def test_four_agent_exhaustive_audit_matches_paper_counts():
    result = run_audit(num_agents=4, table_trials=3)
    assert result["status"] == "PASS"
    assert result["graph_count"] == 64
    assert result["checks"] == {
        "pointwise": 3780,
        "local_surrogate": 3780,
        "joint_gradient": 3780,
    }
    assert max(result["max_abs_error"].values()) < 1e-10

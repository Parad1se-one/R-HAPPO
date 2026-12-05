from pathlib import Path

from rhappo.integrations.harl import bootstrap


def test_results_root_defaults_to_repo_results(monkeypatch):
    monkeypatch.delenv("RHAPPO_RESULTS_DIR", raising=False)
    assert bootstrap.results_root() == bootstrap.repo_root() / "outputs"


def test_results_root_supports_repo_relative_override(monkeypatch):
    monkeypatch.setenv("RHAPPO_RESULTS_DIR", "tmp/rhappo-results")
    assert bootstrap.results_root() == bootstrap.repo_root() / "tmp" / "rhappo-results"


def test_results_root_supports_absolute_override(monkeypatch):
    absolute_path = Path("/tmp/rhappo-results")
    monkeypatch.setenv("RHAPPO_RESULTS_DIR", str(absolute_path))
    assert bootstrap.results_root() == absolute_path

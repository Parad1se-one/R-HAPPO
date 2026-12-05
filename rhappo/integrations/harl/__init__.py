"""HARL integration helpers."""

from rhappo.integrations.harl.bootstrap import ensure_harl_on_path, repo_root

__all__ = ["ensure_harl_on_path", "repo_root", "RHAPPOHARunner"]


def __getattr__(name):
    if name == "RHAPPOHARunner":
        from rhappo.integrations.harl.rhappo_runner import RHAPPOHARunner

        return RHAPPOHARunner
    raise AttributeError(name)

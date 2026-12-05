"""Bootstrap helpers for the vendored GRF_MARL stack."""

from __future__ import annotations

import importlib
from importlib.util import find_spec
from pathlib import Path
import os
import sys

from rhappo.integrations.harl.bootstrap import repo_root


def _repo_relative_path(path_str: str) -> Path:
    candidate = Path(path_str).expanduser()
    if not candidate.is_absolute():
        candidate = repo_root() / candidate
    return candidate


def grf_marl_root() -> Path:
    return _repo_relative_path(os.environ.get("RHAPPO_GRF_MARL_ROOT", "external/GRF_MARL-main"))


def grf_results_root() -> Path:
    return _repo_relative_path(os.environ.get("RHAPPO_RESULTS_DIR", "outputs"))


def ensure_grf_marl_on_path() -> Path:
    root = grf_marl_root()
    light_malib = root / "light_malib"
    if not root.exists() or not light_malib.exists():
        raise FileNotFoundError(
            f"GRF_MARL runtime not found at {root}; run "
            f"`python scripts/setup_football.py --download` and install its simulator dependencies."
        )
    for candidate in (str(root), str(repo_root())):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
    return root


def collect_grf_marl_precheck() -> dict[str, object]:
    root = grf_marl_root()
    module_errors: dict[str, str] = {}
    modules: dict[str, bool] = {}
    for name in ("ray", "omegaconf", "easydict", "gfootball", "tree", "yaml"):
        if find_spec(name) is None:
            modules[name] = False
            module_errors[name] = "module not found"
            continue
        try:
            importlib.import_module(name)
            modules[name] = True
        except Exception as exc:
            modules[name] = False
            module_errors[name] = f"{type(exc).__name__}: {exc}"
    ok = root.exists() and (root / "light_malib").exists() and all(modules.values())
    return {
        "ok": bool(ok),
        "root": str(root),
        "modules": modules,
        "module_errors": module_errors,
        "hint": (
            ""
            if ok
            else "Run `python scripts/setup_football.py --download` and install "
            "the pinned GRF_MARL runtime dependencies plus gfootball."
        ),
    }

"""Bootstrap helpers for importing the local HARL submodule."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _repo_relative_path(path_str: str) -> Path:
    candidate = Path(path_str).expanduser()
    if not candidate.is_absolute():
        candidate = repo_root() / candidate
    return candidate


def harl_root() -> Path:
    return repo_root() / "external" / "HARL"


def results_root() -> Path:
    return _repo_relative_path(os.environ.get("RHAPPO_RESULTS_DIR", "outputs"))


def ensure_numpy_compat_aliases() -> None:
    alias_pairs = {
        "bool": np.bool_,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "str": str,
    }
    for alias, target in alias_pairs.items():
        if alias not in np.__dict__:
            setattr(np, alias, target)


def ensure_harl_on_path() -> Path:
    ensure_numpy_compat_aliases()
    root = repo_root()
    harl = harl_root()
    if not harl.exists():
        raise FileNotFoundError(
            f"HARL source not found at {harl}; restore external/HARL from the R-HAPPO source checkout."
        )
    for candidate in (str(harl), str(root)):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
    return harl

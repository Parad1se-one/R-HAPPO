"""Bootstrap helpers for the vendored official A2PO stack."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import sys

from rhappo.integrations.harl.bootstrap import (
    ensure_numpy_compat_aliases,
    repo_root,
)


def a2po_root() -> Path:
    return repo_root() / "external" / "A2PO-ICLR2023-main"


def ensure_a2po_on_path() -> Path:
    ensure_numpy_compat_aliases()
    root = a2po_root()
    onpolicy_root = root / "onpolicy"
    if not root.exists() or not onpolicy_root.exists():
        raise FileNotFoundError(
            f"Official A2PO source not found at {root}; restore "
            f"external/A2PO-ICLR2023-main from the R-HAPPO source checkout."
        )
    for candidate in (str(root), str(repo_root())):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
    return root


def collect_a2po_precheck() -> dict[str, object]:
    root = a2po_root()
    modules = {
        name: (find_spec(name) is not None)
        for name in (
            "tensorboardX",
            "yaml",
            "smac",
            "pysc2",
            "s2clientprotocol",
            "absl",
        )
    }
    ok = root.exists() and (root / "onpolicy").exists() and all(modules.values())
    return {
        "ok": bool(ok),
        "root": str(root),
        "modules": modules,
        "hint": (
            ""
            if ok
            else "Restore the vendored A2PO source if needed, and install its "
            "SMAC/PySC2 dependencies listed in docs/REPRODUCING.md."
        ),
    }

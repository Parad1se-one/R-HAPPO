"""Official A2PO integration helpers."""

from .bootstrap import a2po_root, collect_a2po_precheck, ensure_a2po_on_path
from importlib import import_module


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = ".configuration" if name in {
        "DEFAULT_A2PO_OTHER_CLIP_PARAM", "VALID_A2PO_ORDER_STRATEGIES",
        "build_official_a2po_args", "normalize_a2po_order_strategy"
    } else ".smac_runner"
    return getattr(import_module(module, __name__), name)

__all__ = [
    "DEFAULT_A2PO_OTHER_CLIP_PARAM",
    "VALID_A2PO_ORDER_STRATEGIES",
    "a2po_root",
    "build_a2po_order",
    "build_official_a2po_args",
    "build_rooted_forest_condition_mask",
    "clip_other_agent_factor",
    "collect_a2po_precheck",
    "ensure_a2po_on_path",
    "normalize_a2po_order_strategy",
    "run_official_a2po_smac",
]

import numpy as np
import pytest

pytest.importorskip("gymnasium", reason="Install rhappo[training] for environment-adapter tests")

from rhappo.integrations.harl.mamujoco_compat import (
    scatter_group_actions,
    validate_action_groups,
)


def test_validate_action_groups_resolves_full_cover():
    base_labels = ("a", "b", "c", "d")
    action_groups = (("a", "c"), ("b",), ("d",))
    indices = validate_action_groups(base_labels=base_labels, action_groups=action_groups)
    assert indices == ((0, 2), (1,), (3,))


def test_validate_action_groups_rejects_duplicates():
    base_labels = ("a", "b", "c")
    with pytest.raises(ValueError):
        validate_action_groups(
            base_labels=base_labels,
            action_groups=(("a", "b"), ("b", "c")),
        )


def test_scatter_group_actions_maps_non_contiguous_indices():
    actions = [
        np.array([0.1, 0.3], dtype=np.float32),
        np.array([0.2], dtype=np.float32),
        np.array([0.4], dtype=np.float32),
    ]
    flat = scatter_group_actions(
        actions=actions,
        action_group_indices=((0, 2), (1,), (3,)),
        base_action_dim=4,
    )
    np.testing.assert_allclose(flat, np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32))

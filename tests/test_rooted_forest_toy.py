from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gym", reason="Install rhappo[training] for learned-environment tests")

from rhappo.envs.rooted_forest_toy import (
    FOREST2X7_PARENTS,
    TREE7_PARENTS,
    RootedForestToyEnv,
    ancestor_sets,
)
from rhappo.experiments.factored import configure_toy_args


def test_tree7_ancestor_sets_are_exact():
    closures = ancestor_sets(TREE7_PARENTS)

    assert closures[0] == frozenset()
    assert closures[4] == frozenset({0, 1})
    assert closures[6] == frozenset({0, 2})


def test_forest2x7_has_independent_depth_two_closures():
    closures = ancestor_sets(FOREST2X7_PARENTS)

    assert closures[6] == frozenset({0, 2})
    assert closures[13] == frozenset({7, 9})
    assert closures[7] == frozenset()


def test_tree7_shapes_rewards_and_episode_boundary():
    env = RootedForestToyEnv({"noise_eta": 0.0, "horizon": 4})
    env.seed(7)
    obs, share_obs, available_actions = env.reset()

    assert obs.shape == (7, 8)
    assert share_obs.shape == (7, 8)
    assert available_actions.shape == (7, 2)
    for step in range(4):
        obs, share_obs, rewards, dones, infos, available_actions = env.step(
            np.zeros((7, 1), dtype=np.int64)
        )
        assert rewards.shape == (7, 1)
        assert np.all(rewards == rewards[0])
        assert 0.0 <= rewards[0, 0] <= 1.0
        assert bool(np.all(dones)) is (step == 3)
        assert len(infos[0]["local_rewards"]) == 7


def test_observation_contains_only_self_and_ancestors():
    env = RootedForestToyEnv({"noise_eta": 0.0})
    env._state = np.asarray([1, 0, 1, 1, 0, 1, 0], dtype=np.int8)
    env._time = 2

    leaf_obs = env.get_obs()[4]

    assert leaf_obs[0] == pytest.approx(0.5)
    assert leaf_obs[1] == 1.0
    assert leaf_obs[2] == 0.0
    assert leaf_obs[5] == 0.0
    assert np.all(leaf_obs[[3, 4, 6, 7]] == -1.0)


def test_nonancestor_changes_do_not_affect_leaf_local_factor():
    base_state = np.asarray([1, 0, 1, 1, 0, 1, 0], dtype=np.int8)
    base_actions = np.asarray([0, 1, 0, 1, 0, 1, 0], dtype=np.int64)
    changed_state = base_state.copy()
    changed_actions = base_actions.copy()
    changed_state[1] ^= 1
    changed_actions[4] ^= 1

    env_a = RootedForestToyEnv({"noise_eta": 0.0})
    env_b = RootedForestToyEnv({"noise_eta": 0.0})
    env_a._state = base_state.copy()
    env_b._state = changed_state.copy()

    result_a = env_a.step(base_actions)
    result_b = env_b.step(changed_actions)

    leaf = 6
    assert result_a[4][leaf]["local_reward"] == result_b[4][leaf]["local_reward"]
    assert result_a[4][leaf]["next_state_bits"][leaf] == result_b[4][leaf][
        "next_state_bits"
    ][leaf]


def test_other_tree_changes_do_not_affect_forest_leaf_local_factor():
    env_a = RootedForestToyEnv({"graph_type": "forest2x7", "noise_eta": 0.0})
    env_b = RootedForestToyEnv({"graph_type": "forest2x7", "noise_eta": 0.0})
    state = np.asarray([1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0], dtype=np.int8)
    actions = np.asarray([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    env_a._state = state.copy()
    env_b._state = state.copy()
    env_b._state[7:] ^= 1
    changed_actions = actions.copy()
    changed_actions[7:] ^= 1

    result_a = env_a.step(actions)
    result_b = env_b.step(changed_actions)

    leaf = 6
    assert result_a[4][leaf]["local_reward"] == result_b[4][leaf]["local_reward"]
    assert result_a[4][leaf]["next_state_bits"][leaf] == result_b[4][leaf][
        "next_state_bits"
    ][leaf]


def test_forest2x7_harl_shapes():
    env = RootedForestToyEnv({"graph_type": "forest2x7"})
    env.seed(9)
    obs, share_obs, available_actions = env.reset()

    assert obs.shape == (14, 15)
    assert share_obs.shape == (14, 15)
    assert available_actions.shape == (14, 2)
    assert env.get_env_info()["depths"][-1] == 2


def test_seed_reproduces_initial_state_and_transition_noise():
    env_a = RootedForestToyEnv()
    env_b = RootedForestToyEnv()
    env_a.seed(23)
    env_b.seed(23)

    reset_a = env_a.reset()
    reset_b = env_b.reset()
    np.testing.assert_array_equal(reset_a[0], reset_b[0])
    step_a = env_a.step(np.ones(7, dtype=np.int64))
    step_b = env_b.step(np.ones(7, dtype=np.int64))
    np.testing.assert_array_equal(step_a[0], step_b[0])
    np.testing.assert_array_equal(step_a[2], step_b[2])


def test_happo_and_rhappo_configs_are_matched_except_factor():
    common = {
        "seed": 3,
        "total_env_steps": 20_000,
        "log_interval": 10_000,
        "n_rollout_threads": 20,
        "cuda": False,
    }
    happo = configure_toy_args(method="happo", exp_name="h", **common)
    rhappo = configure_toy_args(method="rhappo", exp_name="r", **common)

    _, happo_algo, happo_env = happo
    _, rhappo_algo, rhappo_env = rhappo
    assert happo_env == rhappo_env
    assert happo_algo["algo"]["rhappo_order_seed"] == rhappo_algo["algo"][
        "rhappo_order_seed"
    ]
    assert happo_algo["algo"]["rhappo_order_strategy"] == "random_topo"
    assert happo_algo["algo"]["rhappo_factor_strategy"] == "predecessor"
    assert rhappo_algo["algo"]["rhappo_factor_strategy"] == "ancestor"


def test_forest_config_selects_matching_scenario_and_partition():
    _, _, env_args = configure_toy_args(
        method="rhappo",
        graph_type="forest2x7",
        seed=4,
        total_env_steps=20_000,
        log_interval=10_000,
        n_rollout_threads=20,
        cuda=False,
        exp_name="forest",
    )

    assert env_args["scenario"] == "RF-Forest-2x7"
    assert env_args["rhappo_partition"] == "two_balanced_binary_trees"


def test_harl_vector_adapter_shapes():
    from rhappo.integrations.harl.rooted_forest_toy import (
        make_rooted_forest_vec_env,
    )

    envs = make_rooted_forest_vec_env(
        5,
        1,
        {"graph_type": "tree7", "horizon": 4, "noise_eta": 0.03},
        eval_mode=False,
    )
    try:
        obs, share_obs, available_actions = envs.reset()
        assert obs.shape == (1, 7, 8)
        output = envs.step(np.zeros((1, 7, 1), dtype=np.int64))
        assert output[2].shape == (1, 7, 1)
        assert output[3].shape == (1, 7)
        assert available_actions.shape == (1, 7, 2)
    finally:
        envs.close()

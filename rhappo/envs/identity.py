"""Pure environment-ID resolution, available without simulator imports."""
SCENARIO_VERSION_MAP = {
    'Ant-v2': 'Ant-v5', 'HalfCheetah-v2': 'HalfCheetah-v5',
    'Walker2d-v2': 'Walker2d-v5', 'Humanoid-v2': 'Humanoid-v5',
}


def effective_mamujoco_scenario(requested):
    return SCENARIO_VERSION_MAP.get(requested, requested)

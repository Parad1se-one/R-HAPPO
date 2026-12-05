"""MA-MuJoCo task manifests for R-HAPPO."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from typing import Sequence

from rhappo.integrations.harl.bootstrap import ensure_harl_on_path, repo_root
from rhappo.utils.dag_utils import RootedForestSpec, load_rooted_forest_spec
from rhappo.envs.identity import effective_mamujoco_scenario


REPO_ROOT = repo_root()
DAG_DIR = REPO_ROOT / "rhappo" / "configs" / "dags"


@dataclass(frozen=True)
class MAMuJoCoTaskSpec:
    task: str
    scenario: str
    agent_conf: str
    dag_path: Path
    partition: str
    gymnasium_scenario: str | None = None
    action_groups: tuple[tuple[str, ...], ...] | None = None
    tuned_config_path: Path | None = None
    trainable: bool = True
    notes: tuple[str, ...] = ()

    def load_schedule(self) -> RootedForestSpec:
        return load_rooted_forest_spec(self.dag_path)

    def to_env_args(self) -> dict[str, object]:
        if not self.trainable:
            raise ValueError(
                f"{self.task} partition {self.partition} is analysis-only in R-HAPPO"
            )
        env_args = {
            "scenario": self.scenario,
            "agent_conf": self.agent_conf,
            "agent_obsk": 0,
            "episode_limit": 1000,
            "state_type": "EP",
            "rhappo_partition": self.partition,
            "rhappo_dag_path": str(self.dag_path),
        }
        env_args['gymnasium_scenario'] = self.gymnasium_scenario or effective_mamujoco_scenario(self.scenario)
        if self.action_groups:
            env_args["rhappo_action_groups"] = [
                list(group) for group in self.action_groups
            ]
        return env_args


_TASK_REGISTRY = {
    ("ant-v2", "a"): MAMuJoCoTaskSpec(
        task="Ant-v2",
        scenario="Ant-v2",
        agent_conf="8x1",
        dag_path=DAG_DIR / "ant_8_agent_a.yaml",
        partition="a",
        notes=("Uses HARL native 8x1 Ant partition.",),
    ),
    ("halfcheetah-v2", "default"): MAMuJoCoTaskSpec(
        task="HalfCheetah-v2",
        scenario="HalfCheetah-v2",
        agent_conf="6x1",
        dag_path=DAG_DIR / "halfcheetah_6_agent.yaml",
        partition="default",
    ),
    ("walker2d-v2", "default"): MAMuJoCoTaskSpec(
        task="Walker2d-v2",
        scenario="Walker2d-v2",
        agent_conf="6x1",
        dag_path=DAG_DIR / "walker2d_6_agent.yaml",
        partition="default",
    )
}


def _normalize_task(task: str) -> str:
    return task.strip().lower()


def get_mamujoco_task(task: str, partition: str | None = None) -> MAMuJoCoTaskSpec:
    normalized_task = _normalize_task(task)
    normalized_partition = (partition or "").strip().lower()
    if normalized_task == "ant":
        normalized_task = "ant-v2"
    if normalized_task == "halfcheetah":
        normalized_task = "halfcheetah-v2"
    if normalized_task == "walker2d":
        normalized_task = "walker2d-v2"

    if not normalized_partition:
        if normalized_task == "ant-v2":
            normalized_partition = "a"
        else:
            normalized_partition = "default"

    try:
        return _TASK_REGISTRY[(normalized_task, normalized_partition)]
    except KeyError as exc:
        raise KeyError(f"unsupported MA-MuJoCo task={task!r}, partition={partition!r}") from exc


def write_analysis_manifest(task_spec: MAMuJoCoTaskSpec, output_path: Path | None = None) -> Path:
    schedule = task_spec.load_schedule()
    payload = {
        "task": task_spec.task,
        "scenario": task_spec.scenario,
        "agent_conf": task_spec.agent_conf,
        "partition": task_spec.partition,
        "gymnasium_scenario": task_spec.gymnasium_scenario,
        "tuned_config_path": str(task_spec.tuned_config_path) if task_spec.tuned_config_path else "",
        "action_groups": [list(group) for group in (task_spec.action_groups or ())],
        "trainable": task_spec.trainable,
        "notes": list(task_spec.notes),
        "topological_order": list(schedule.topological_order),
        "agent_names": list(schedule.agent_names),
        "cond_set_sizes": schedule.cond_set_sizes(),
        "edges": [list(edge) for edge in schedule.edges],
    }
    destination = output_path or (
        REPO_ROOT / "outputs" / "metadata" / "mamujoco" / f"{task_spec.task.lower()}_{task_spec.partition}_analysis.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return destination


def precheck_mamujoco_task(task_spec: MAMuJoCoTaskSpec) -> dict[str, object]:
    """Try to instantiate the HARL MA-MuJoCo environment and validate agent counts."""

    ensure_harl_on_path()
    from rhappo.integrations.harl.mamujoco_compat import CompatMujocoMulti

    schedule = task_spec.load_schedule()
    env = CompatMujocoMulti(env_args=task_spec.to_env_args())
    try:
        action_dims = [int(space.shape[0]) for space in env.true_action_space]
        action_group_indices = [
            [int(index) for index in indices]
            for indices in getattr(env, "action_group_indices", [])
        ]
        index_cover = sorted({index for group in action_group_indices for index in group})
        base_action_dim = int(getattr(env.env.action_space, "shape", [0])[0])
        return {
            "task": task_spec.task,
            "scenario": task_spec.scenario,
            'requested_scenario': task_spec.scenario,
            'gymnasium_scenario': env.gymnasium_scenario,
            'effective_gymnasium_scenario': env.gymnasium_scenario,
            'wrapper': type(env).__module__ + '.' + type(env).__name__,
            "agent_conf": task_spec.agent_conf,
            "partition": task_spec.partition,
            "n_agents": env.n_agents,
            "dag_agents": schedule.num_agents,
            "action_dims": action_dims,
            "base_action_dim": base_action_dim,
            "action_group_count": len(action_group_indices),
            "action_group_indices": action_group_indices,
            "action_group_cover_indices": index_cover,
            "action_group_cover_complete": index_cover == list(range(base_action_dim)),
        }
    finally:
        env.close()

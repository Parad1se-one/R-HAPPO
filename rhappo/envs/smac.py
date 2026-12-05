"""SMAC task manifests and runtime checks for R-HAPPO experiments."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
import json
import os
from pathlib import Path
from typing import Any

from rhappo.integrations.harl.bootstrap import ensure_harl_on_path, repo_root
from rhappo.utils.dag_utils import RootedForestSpec, load_rooted_forest_spec


REPO_ROOT = repo_root()
DAG_DIR = REPO_ROOT / "rhappo" / "configs" / "dags"
HARL_SMAC_TUNED_CONFIG_ROOT = REPO_ROOT / "external" / "HARL" / "tuned_configs" / "smac"
DEFAULT_SC2PATH = Path.home() / "StarCraftII"
SMAC_SETUP_HINT = (
    "Install StarCraft II and the SMAC/PySC2 runtime, set SC2PATH, "
    "and follow docs/REPRODUCING.md."
)


@dataclass(frozen=True)
class SMACTaskSpec:
    task: str
    map_name: str
    dag_path: Path
    partition: str = "3x9_balanced"
    tuned_config: Path | None = None
    trainable: bool = True
    expected_agents: int = 27
    expected_enemies: int = 30
    episode_limit: int = 180

    def load_schedule(self) -> RootedForestSpec:
        return load_rooted_forest_spec(self.dag_path)

    def to_env_args(self) -> dict[str, object]:
        return {
            "map_name": self.map_name,
            "state_type": "FP",
            "rhappo_partition": self.partition,
            "rhappo_dag_path": str(self.dag_path),
        }

    def tuned_config_path(self) -> Path:
        if self.tuned_config is None:
            raise FileNotFoundError(f"missing tuned config for SMAC task={self.task!r}")
        return self.tuned_config


_TASK_REGISTRY = {
    "27m_vs_30m": {
        "3x9": SMACTaskSpec(
            task="27m_vs_30m",
            map_name="27m_vs_30m",
            dag_path=DAG_DIR / "smac_27m_vs_30m_3x9.yaml",
            partition="3x9",
            tuned_config=HARL_SMAC_TUNED_CONFIG_ROOT / "27m_vs_30m" / "happo" / "config.json",
        ),
        "3x9_balanced": SMACTaskSpec(
            task="27m_vs_30m",
            map_name="27m_vs_30m",
            dag_path=DAG_DIR / "smac_27m_vs_30m_3x9_balanced.yaml",
            partition="3x9_balanced",
            tuned_config=HARL_SMAC_TUNED_CONFIG_ROOT / "27m_vs_30m" / "happo" / "config.json",
        ),
        "3x9_deep": SMACTaskSpec(
            task="27m_vs_30m",
            map_name="27m_vs_30m",
            dag_path=DAG_DIR / "smac_27m_vs_30m_3x9_deep.yaml",
            partition="3x9_deep",
            tuned_config=HARL_SMAC_TUNED_CONFIG_ROOT / "27m_vs_30m" / "happo" / "config.json",
        ),
        "3x9_wide": SMACTaskSpec(
            task="27m_vs_30m",
            map_name="27m_vs_30m",
            dag_path=DAG_DIR / "smac_27m_vs_30m_3x9_wide.yaml",
            partition="3x9_wide",
            tuned_config=HARL_SMAC_TUNED_CONFIG_ROOT / "27m_vs_30m" / "happo" / "config.json",
        ),
    },
    "3s5z": {
        "three_team_command": SMACTaskSpec(
            task="3s5z",
            map_name="3s5z",
            dag_path=DAG_DIR / "smac_3s5z_three_team_command.yaml",
            partition="three_team_command",
            tuned_config=HARL_SMAC_TUNED_CONFIG_ROOT / "3s5z" / "happo" / "config.json",
            expected_agents=8,
            expected_enemies=8,
            episode_limit=150,
        ),
    },
    "3s5z_vs_3s6z": {
        "three_team_command": SMACTaskSpec(
            task="3s5z_vs_3s6z",
            map_name="3s5z_vs_3s6z",
            dag_path=DAG_DIR / "smac_3s5z_vs_3s6z_three_team_command.yaml",
            partition="three_team_command",
            tuned_config=HARL_SMAC_TUNED_CONFIG_ROOT / "3s5z_vs_3s6z" / "happo" / "config.json",
            expected_agents=8,
            expected_enemies=9,
            episode_limit=170,
        ),
    },
    "mmm2": {
        "role_command": SMACTaskSpec(
            task="MMM2",
            map_name="MMM2",
            dag_path=DAG_DIR / "smac_MMM2_role_command.yaml",
            partition="role_command",
            tuned_config=HARL_SMAC_TUNED_CONFIG_ROOT / "MMM2" / "happo" / "config.json",
            expected_agents=10,
            expected_enemies=12,
            episode_limit=180,
        ),
    }
}


def available_smac_tasks() -> tuple[str, ...]:
    return tuple(sorted(_TASK_REGISTRY.keys()))


def available_smac_partitions(task: str = "27m_vs_30m") -> tuple[str, ...]:
    normalized = task.strip().lower()
    try:
        registry = _TASK_REGISTRY[normalized]
    except KeyError as exc:
        raise KeyError(f"unsupported SMAC task={task!r}") from exc
    return tuple(registry.keys())


def default_smac_partition(task: str = "27m_vs_30m") -> str:
    normalized = task.strip().lower()
    if normalized == "27m_vs_30m":
        return "3x9_balanced"
    if normalized == "3s5z":
        return "three_team_command"
    if normalized == "3s5z_vs_3s6z":
        return "three_team_command"
    if normalized == "mmm2":
        return "role_command"
    raise KeyError(f"unsupported SMAC task={task!r}")


def get_smac_task(task: str = "27m_vs_30m", *, partition: str = "3x9_balanced") -> SMACTaskSpec:
    normalized = task.strip().lower()
    normalized_partition = partition.strip().lower()
    try:
        registry = _TASK_REGISTRY[normalized]
    except KeyError as exc:
        raise KeyError(f"unsupported SMAC task={task!r}") from exc
    try:
        return registry[normalized_partition]
    except KeyError as exc:
        supported = ", ".join(sorted(registry))
        raise KeyError(
            f"unsupported SMAC partition={partition!r} for task={task!r}; "
            f"supported partitions: {supported}"
        ) from exc


def _sc2path() -> Path:
    return Path(os.environ.get("SC2PATH", str(DEFAULT_SC2PATH))).expanduser()


def _smac_map_path(sc2path: Path, map_name: str) -> Path:
    return sc2path / "Maps" / "SMAC_Maps" / f"{map_name}.SC2Map"


def _module_check(module_name: str) -> dict[str, object]:
    return {
        "name": module_name,
        "ok": find_spec(module_name) is not None,
    }


def _harl_map_params(map_name: str) -> dict[str, Any] | None:
    ensure_harl_on_path()
    from harl.envs.smac.smac_maps import get_map_params

    return dict(get_map_params(map_name))


def collect_smac_precheck(task_spec: SMACTaskSpec | None = None) -> dict[str, object]:
    task_spec = task_spec or get_smac_task()
    sc2path = _sc2path()
    map_path = _smac_map_path(sc2path, task_spec.map_name)
    modules = [_module_check(name) for name in ("smac", "pysc2", "s2clientprotocol")]

    map_params = None
    map_registry_error = ""
    if all(item["ok"] for item in modules):
        try:
            map_params = _harl_map_params(task_spec.map_name)
        except Exception as exc:  # pragma: no cover - depends on optional SMAC runtime
            map_registry_error = f"{type(exc).__name__}: {exc}"

    checks = {
        "python_modules": modules,
        "sc2path": str(sc2path),
        "sc2path_exists": sc2path.exists(),
        "map_path": str(map_path),
        "map_exists": map_path.exists(),
        "harl_map_registry": map_params,
        "harl_map_registry_error": map_registry_error,
    }
    module_ok = all(item["ok"] for item in modules)
    registry_ok = bool(
        map_params
        and int(map_params.get("n_agents", -1)) == task_spec.expected_agents
        and int(map_params.get("n_enemies", -1)) == task_spec.expected_enemies
    )
    ok = module_ok and checks["sc2path_exists"] and checks["map_exists"] and registry_ok
    return {
        "ok": bool(ok),
        "task": task_spec.task,
        "map_name": task_spec.map_name,
        "checks": checks,
        "hint": "" if ok else SMAC_SETUP_HINT,
    }


def precheck_smac_task(task_spec: SMACTaskSpec | None = None) -> dict[str, object]:
    result = collect_smac_precheck(task_spec)
    if not result["ok"]:
        raise RuntimeError(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def write_smac_analysis_manifest(
    task_spec: SMACTaskSpec,
    output_path: Path | None = None,
) -> Path:
    schedule = task_spec.load_schedule()
    payload = {
        "task": task_spec.task,
        "map_name": task_spec.map_name,
        "partition": task_spec.partition,
        "trainable": task_spec.trainable,
        "expected_agents": task_spec.expected_agents,
        "expected_enemies": task_spec.expected_enemies,
        "episode_limit": task_spec.episode_limit,
        "topological_order": list(schedule.topological_order),
        "agent_names": list(schedule.agent_names),
        "cond_set_sizes": schedule.cond_set_sizes(),
        "edges": [list(edge) for edge in schedule.edges],
    }
    destination = output_path or (
        REPO_ROOT / "outputs" / "metadata" / "smac" / f"{task_spec.task}_{task_spec.partition}_analysis.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return destination

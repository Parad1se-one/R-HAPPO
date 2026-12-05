"""GRF task manifests and runtime checks for R-HAPPO via GRF_MARL."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from rhappo.integrations.grf_marl.bootstrap import (
    collect_grf_marl_precheck,
    ensure_grf_marl_on_path,
    grf_marl_root,
)
from rhappo.integrations.harl.bootstrap import repo_root
from rhappo.utils.dag_utils import RootedForestSpec, load_rooted_forest_spec


REPO_ROOT = repo_root()
DAG_DIR = REPO_ROOT / "rhappo" / "configs" / "dags"
GRF_ROOT = grf_marl_root()
GRF_EXPR_DIR = GRF_ROOT / "expr_configs" / "cooperative_MARL_benchmark" / "academy"
GRF_SETUP_HINT = (
    "Run `python scripts/setup_football.py --download`, install the upstream "
    "GRF_MARL/gfootball runtime, and follow docs/REPRODUCING.md."
)


@dataclass(frozen=True)
class GRFTaskSpec:
    task: str
    scenario_name: str
    template_dir: Path
    dag_path: Path
    expected_left_controls: int
    expected_right_controls: int = 1
    rollout_length: int = 400
    trainable: bool = True

    def load_schedule(self) -> RootedForestSpec:
        return load_rooted_forest_spec(self.dag_path)

    def config_path(self, algo_name: str) -> Path:
        mapping = {
            "happo": self.template_dir / "happo.yaml",
            "rhappo": self.template_dir / "happo.yaml",
            "mappo": self.template_dir / "mappo.yaml",
            "ippo": self.template_dir / "ippo.yaml",
        }
        try:
            return mapping[algo_name]
        except KeyError as exc:
            supported = ", ".join(sorted(mapping))
            raise KeyError(
                f"unsupported GRF algo_name={algo_name!r}; supported: {supported}"
            ) from exc

    def to_env_summary(self) -> dict[str, object]:
        return {
            "scenario_name": self.scenario_name,
            "left_controls": self.expected_left_controls,
            "right_controls": self.expected_right_controls,
            "dag_path": str(self.dag_path),
        }


_TASK_REGISTRY = {
    "academy_counterattack_hard": GRFTaskSpec(
        task="academy_counterattack_hard",
        scenario_name="benchmark_academy_counterattack_hard",
        template_dir=GRF_EXPR_DIR / "counterattack",
        dag_path=DAG_DIR / "grf_academy_counterattack_hard_10_ball_progression.yaml",
        expected_left_controls=10,
    ),
}


def available_grf_tasks() -> tuple[str, ...]:
    return tuple(_TASK_REGISTRY.keys())


def get_grf_task(task: str = "academy_counterattack_hard") -> GRFTaskSpec:
    normalized = task.strip().lower()
    try:
        return _TASK_REGISTRY[normalized]
    except KeyError as exc:
        supported = ", ".join(sorted(_TASK_REGISTRY))
        raise KeyError(f"unsupported GRF task={task!r}; supported: {supported}") from exc


def collect_grf_precheck(task_spec: GRFTaskSpec | None = None) -> dict[str, object]:
    task_spec = task_spec or get_grf_task()
    bootstrap = collect_grf_marl_precheck()
    checks: dict[str, object] = {
        "bootstrap": bootstrap,
        "task": task_spec.task,
        "scenario_name": task_spec.scenario_name,
        "template_dir": str(task_spec.template_dir),
        "template_dir_exists": task_spec.template_dir.exists(),
        "happo_config": str(task_spec.config_path("happo")),
        "happo_config_exists": task_spec.config_path("happo").exists(),
        "mappo_config": str(task_spec.config_path("mappo")),
        "mappo_config_exists": task_spec.config_path("mappo").exists(),
        "ippo_config": str(task_spec.config_path("ippo")),
        "ippo_config_exists": task_spec.config_path("ippo").exists(),
        "dag_path": str(task_spec.dag_path),
        "dag_exists": task_spec.dag_path.exists(),
    }
    schedule_error = ""
    schedule_summary: dict[str, object] | None = None
    if checks["dag_exists"]:
        try:
            schedule = task_spec.load_schedule()
            schedule_summary = {
                "num_agents": schedule.num_agents,
                "topological_order": list(schedule.topological_order),
            }
            checks["dag_num_agents_match"] = schedule.num_agents == task_spec.expected_left_controls
        except Exception as exc:
            schedule_error = f"{type(exc).__name__}: {exc}"
            checks["dag_num_agents_match"] = False
    else:
        checks["dag_num_agents_match"] = False

    runtime_error = ""
    runtime_summary: dict[str, object] | None = None
    if bootstrap["ok"]:
        try:
            ensure_grf_marl_on_path()
            from light_malib.utils.cfg import load_cfg  # type: ignore

            cfg = load_cfg(str(task_spec.config_path("happo")))
            scenario = cfg.rollout_manager.worker.envs[0].scenario_config
            runtime_summary = {
                "template_env_name": scenario.env_name,
                "template_left_controls": int(scenario.number_of_left_players_agent_controls),
                "template_right_controls": int(scenario.number_of_right_players_agent_controls),
            }
            checks["scenario_name_match"] = scenario.env_name == task_spec.scenario_name
            checks["left_controls_match"] = (
                int(scenario.number_of_left_players_agent_controls)
                == task_spec.expected_left_controls
            )
            checks["right_controls_match"] = (
                int(scenario.number_of_right_players_agent_controls)
                == task_spec.expected_right_controls
            )
        except Exception as exc:
            runtime_error = f"{type(exc).__name__}: {exc}"
            checks["scenario_name_match"] = False
            checks["left_controls_match"] = False
            checks["right_controls_match"] = False
    else:
        checks["scenario_name_match"] = False
        checks["left_controls_match"] = False
        checks["right_controls_match"] = False

    ok = bool(
        bootstrap["ok"]
        and checks["template_dir_exists"]
        and checks["happo_config_exists"]
        and checks["mappo_config_exists"]
        and checks["ippo_config_exists"]
        and checks["dag_exists"]
        and checks["dag_num_agents_match"]
        and checks["scenario_name_match"]
        and checks["left_controls_match"]
        and checks["right_controls_match"]
    )

    return {
        "ok": ok,
        "task": task_spec.task,
        "checks": checks,
        "schedule_summary": schedule_summary,
        "schedule_error": schedule_error,
        "runtime_summary": runtime_summary,
        "runtime_error": runtime_error,
        "hint": "" if ok else GRF_SETUP_HINT,
    }


def precheck_grf_task(task_spec: GRFTaskSpec | None = None) -> dict[str, object]:
    result = collect_grf_precheck(task_spec)
    if not result["ok"]:
        raise RuntimeError(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def write_grf_analysis_manifest(
    task_spec: GRFTaskSpec,
    output_path: Path | None = None,
) -> Path:
    schedule = task_spec.load_schedule()
    payload = {
        "task": task_spec.task,
        "scenario_name": task_spec.scenario_name,
        "trainable": task_spec.trainable,
        "expected_left_controls": task_spec.expected_left_controls,
        "expected_right_controls": task_spec.expected_right_controls,
        "rollout_length": task_spec.rollout_length,
        "topological_order": list(schedule.topological_order),
        "agent_names": list(schedule.agent_names),
        "cond_set_sizes": schedule.cond_set_sizes(),
        "edges": [list(edge) for edge in schedule.edges],
    }
    destination = output_path or (
        REPO_ROOT / "outputs" / "metadata" / "football" / f"{task_spec.task}_analysis.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return destination


def get_env_spec(task: str = "academy_3_vs_1_with_keeper") -> GRFTaskSpec:
    return get_grf_task(task)

"""One paper experiment registry and explicit effective-configuration resolver."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "configs/experiments.json"


def registry():
    if not REGISTRY_PATH.is_file():
        raise RuntimeError('Use the complete R-HAPPO source ZIP/checkout and '
            "pip install -e '.[test]'; configs/data/external are source-checkout resources.")
    return json.loads(REGISTRY_PATH.read_text())


def resolve(name, profile="paper"):
    document = registry()
    experiments = document["experiments"]
    if name not in experiments:
        raise ValueError(f"Unknown experiment {name!r}; run `rhappo list`.")

    def expand(key, seen=()):
        if key in seen:
            raise ValueError("Cyclic experiment inheritance")
        node = deepcopy(experiments[key])
        parent = expand(node.pop("inherits"), seen + (key,)) if "inherits" in node else deepcopy(document["defaults"])
        if "seeds" in node and node["seeds"] != parent.get("seeds"):
            parent.pop("cohorts", None)
        parent.update(node)
        return parent

    result = expand(name)
    result.update(id=name, profile=profile, result_status="paper_protocol")
    if profile == "unified":
        if result["backend"] not in {"smac", "mamujoco"} or result.get("official_faithful") or "clip" in name:
            raise ValueError("Unified profile supports the HAPPO/R-HAPPO SMAC and MuJoCo comparisons.")
        result.update(threads=20, rollout_length=160, budget=10000000, gamma=.95, clip=.05,
                      actor_lr=.0005, critic_lr=.0005, actor_epochs=5, critic_epochs=5,
                      actor_minibatches=1, critic_minibatches=1, recurrent=True,
                      result_status="new_replication_no_stored_result")
        result.pop("cohorts",None)
    elif profile != "paper":
        raise ValueError(f"Unknown profile {profile!r}")
    if result["backend"] == "controlled":
        result.update(actor_lr=.003, critic_lr=.003, threads=20, rollout_length=100, gamma=.99, clip=.2)
    if result['backend'] == 'mamujoco':
        from .envs.identity import effective_mamujoco_scenario
        result['environment_identity'] = {'requested_scenario': result['task'],
            'effective_gymnasium_scenario': effective_mamujoco_scenario(result['task']),
            'execution_stack': 'Gymnasium v5 compatibility wrapper',
            'archived_task_label': result['task']}
    return result


def effective_configuration(spec, method, seed, cuda=False):
    """Construct the exact HARL configuration without creating environments."""
    backend = spec["backend"]
    if backend in {"smac", "mainmap"} and not spec.get("official_faithful"):
        from .envs.smac import get_smac_task
        from .experiments.smac import configure_smac_harl_args
        task = get_smac_task(spec["task"], partition=spec["partition"])
        algorithm = "happo" if method.startswith("happo_") else "rhappo" if method.startswith("rhappo_") else method
        if backend == "mainmap": algorithm = "happo"
        main, algo, env = configure_smac_harl_args(
            algo_name=algorithm, task_spec=task, seed=seed, total_env_steps=spec["budget"],
            log_interval=spec["eval_interval_steps"], n_rollout_threads=spec["threads"],
            use_eval=True, cuda=cuda, update_order=spec["methods"][method],
            exp_name=f'{spec["id"]}_{method}_seed{seed}')
    elif backend == "mamujoco":
        from .envs.ma_mujoco import get_mamujoco_task
        from .experiments.common import _configure_harl_defaults
        task = get_mamujoco_task(spec["task"], spec["partition"])
        main, algo, env = _configure_harl_defaults(
            algo_name=method, task_spec=task, seed=seed, total_env_steps=spec["budget"],
            log_interval=spec["eval_interval_steps"], n_rollout_threads=spec["threads"],
            use_eval=False, cuda=cuda, update_order=spec["methods"][method])
    elif backend == "factored":
        from .experiments.factored import configure_toy_args
        main, algo, env = configure_toy_args(
            method=method, graph_type=spec["graph_type"], seed=seed, total_env_steps=spec["budget"],
            log_interval=spec["eval_interval_steps"], n_rollout_threads=spec["threads"],
            cuda=cuda, exp_name=f'{spec["id"]}_{method}_seed{seed}')
    elif backend == "controlled":
        from .studies.coparent.tabular_ppo import Config
        return {"controlled": asdict(Config(updates=spec["budget"] // 2000))}
    elif backend == "football":
        records = json.loads((ROOT/spec["configuration_source"]).read_text())
        arm = method + "_shuffle" if method in {"happo", "rhappo"} else method
        record=deepcopy(next(r for r in records if r["arm"] == arm and r["seed"] == seed))
        record["algorithm_config"]["use_cuda"]=bool(cuda)
        if "dag_path" in record["algorithm_config"]:
            from .envs.grf import get_grf_task
            record["algorithm_config"]["dag_path"]=str(get_grf_task(spec["task"]).dag_path)
        return {"scientific_configuration":record,"source_records":spec["configuration_source"]}
    elif spec.get("official_faithful"):
        from .envs.smac import get_smac_task
        from .integrations.a2po_official.configuration import build_official_a2po_args, _jsonable
        args,snapshot=build_official_a2po_args(algo_name=method,
            task_spec=get_smac_task(spec["task"],partition=spec["partition"]),seed=seed,
            total_env_steps=spec["budget"],log_interval=spec["eval_interval_steps"],
            n_rollout_threads=spec["threads"],use_eval=True,cuda=cuda,
            update_order=spec["methods"][method],exp_name=f'{spec["id"]}_{method}_seed{seed}',
            official_faithful=True)
        return {"official_args":_jsonable(vars(args)),"official_snapshot":snapshot}
    else:
        raise ValueError(f"Unsupported backend {backend}")

    # Shared fields are applied explicitly. Per-task structural differences
    # (discrete/continuous actions, observation dimensions) remain backend-owned.
    algo["train"]["episode_length"] = spec["rollout_length"]
    algo["algo"].update(gamma=spec["gamma"], clip_param=spec["clip"],
                         gae_lambda=spec["gae_lambda"], ppo_epoch=spec["actor_epochs"],
                         critic_epoch=spec["critic_epochs"], entropy_coef=spec["entropy_coef"],
                         max_grad_norm=spec["max_grad_norm"])
    algo["model"].update(lr=spec["actor_lr"], critic_lr=spec["critic_lr"])
    if "actor_minibatches" in spec: algo["algo"]["actor_num_mini_batch"] = spec["actor_minibatches"]
    if "critic_minibatches" in spec: algo["algo"]["critic_num_mini_batch"] = spec["critic_minibatches"]
    if "recurrent" in spec: algo["model"]["use_recurrent_policy"] = spec["recurrent"]
    if spec["profile"] == "unified":
        algo["model"].update(hidden_sizes=[64,64,64],recurrent_n=1,data_chunk_length=10)
        interval=max(1,spec["eval_interval_steps"]//(spec["threads"]*spec["rollout_length"]))
        algo["train"].update(log_interval=interval,eval_interval=interval)
    return {"main_args": main, "algo_args": algo, "env_args": env}


def plan(name, method, seed, profile="paper", cuda=False, coupling=.8):
    spec = resolve(name, profile)
    if method not in spec["methods"]: raise ValueError(f"Method must be one of {list(spec['methods'])}")
    if seed not in spec["seeds"]: raise ValueError(f"Seed must be one of {spec['seeds']}")
    if spec["backend"]=="controlled" and cuda:raise ValueError("Controlled tabular studies use the CPU runtime.")
    spec.update(spec.get("method_overrides",{}).get(method,{}))
    if name == "smac27m" and seed in spec.get("cohorts", {}).get("frozen", []):
        spec["methods"]["happo"] = "random_all"
    result = {"experiment":spec, "method":method, "seed":seed,"cuda":bool(cuda),
              "configuration":effective_configuration(spec, method, seed, cuda)}
    if spec["backend"] == "controlled":
        if coupling not in spec["couplings"]: raise ValueError("Coupling outside paper protocol")
        result["coupling"] = coupling
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    result["configuration_sha256"] = hashlib.sha256(encoded).hexdigest()
    return result


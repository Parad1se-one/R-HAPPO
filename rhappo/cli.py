"""Public R-HAPPO entry points; output creation and training require --execute."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .registry import ROOT, plan, registry, resolve


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rhappo", description="R-HAPPO paper reproduction")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List the paper experiments")
    show = sub.add_parser("show", help="Show a resolved paper experiment")
    show.add_argument("experiment")
    show.add_argument("--profile", choices=["paper","unified"], default="paper")
    verify = sub.add_parser("verify", help="Verify paper numbers and evidence integrity")
    verify.add_argument("--extended-only", action="store_true")
    run = sub.add_parser("run", help="Print an exact run plan; --execute starts training")
    run.add_argument("experiment")
    run.add_argument("--method", default="rhappo")
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--profile", choices=["paper","unified"], default="paper")
    run.add_argument("--cuda", action="store_true")
    run.add_argument("--coupling", type=float, default=.8)
    run.add_argument("--output", type=Path)
    run.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "list":
        for name in registry()["experiments"]:
            cfg = resolve(name)
            print(f'{name:25} {cfg["budget"]:>9,} steps  {len(cfg["seeds"]):2} seeds  {cfg["paper"]}')
    elif args.command == "show":
        print(json.dumps(resolve(args.experiment,args.profile), indent=2))
    elif args.command == "verify":
        if not args.extended_only:
            from .verify import main as verify_main
            verify_main()
        from .studies.verify import verify as verify_extended
        print(json.dumps(verify_extended(),indent=2))
    else:
        payload = plan(args.experiment,args.method,args.seed,args.profile,args.cuda,args.coupling)
        if args.output is not None:payload=bind_output(payload,args.output)
        if args.execute:
            if args.output is None: parser.error("--execute requires a new --output directory")
            execute(payload,args.output,args.cuda,args.coupling)
        else:
            print(json.dumps(payload,indent=2))


def bind_output(payload,output):
    result=deepcopy(payload)
    destination=str(output.expanduser().resolve())
    result['output_directory']=destination
    if 'algo_args' in result['configuration']:
        result['configuration']['algo_args']['logger']['log_dir']=destination
    result.pop('configuration_sha256',None)
    result['configuration_sha256']=hashlib.sha256(json.dumps(result,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return result


def execute(payload, output, cuda=None, coupling=None):
    """Execute a plan with common state receipts and an isolated output root."""
    import os
    from .execution import RunReceipt
    payload=bind_output(payload,output)
    if cuda is not None and bool(cuda)!=payload['cuda']:
        raise ValueError('Execution device must match the recorded run plan.')
    spec = payload["experiment"]
    output = output.expanduser().resolve()
    if output.exists(): raise FileExistsError(f"Choose a new output directory: {output}")
    if spec["backend"] == "controlled":
        if payload['coupling'] not in spec['couplings']:
            raise ValueError('Coupling outside paper protocol')
        if coupling is not None and coupling != payload['coupling']:
            raise ValueError('Execution coupling must match the recorded run plan.')
    # Runtime prechecks precede directory creation so a missing simulator
    # produces a clear dependency error and leaves no completed-run receipt.
    if spec["backend"] in {"smac","mainmap"}:
        from .envs.smac import get_smac_task, precheck_smac_task
        task = get_smac_task(spec["task"],partition=spec["partition"])
        runtime = precheck_smac_task(task)
    elif spec["backend"] == "mamujoco":
        from .envs.ma_mujoco import get_mamujoco_task, precheck_mamujoco_task
        runtime = precheck_mamujoco_task(get_mamujoco_task(spec["task"],spec["partition"]))
    elif spec["backend"] == "football":
        from .envs.grf import get_grf_task, precheck_grf_task
        runtime = precheck_grf_task(get_grf_task(spec["task"]))
    else:
        runtime = {'backend': spec['backend']}
    output.mkdir(parents=True,exist_ok=False)
    (output/"resolved_run.json").write_text(json.dumps(payload,indent=2)+"\n")
    previous = os.environ.get('RHAPPO_RESULTS_DIR')
    try:
        os.environ['RHAPPO_RESULTS_DIR'] = str(output)
        with RunReceipt(output, payload, runtime) as receipt:
            steps, evidence = _execute_backend(payload, output)
            receipt.complete(steps, evidence)
    finally:
        if previous is None:
            os.environ.pop('RHAPPO_RESULTS_DIR', None)
        else:
            os.environ['RHAPPO_RESULTS_DIR'] = previous


def _execute_backend(payload, output):
    """Backend adapters consume the configuration stored by execute()."""
    spec = payload['experiment']
    method, seed, cuda = payload['method'], payload['seed'], payload['cuda']
    if spec['backend'] == 'controlled':
        from .studies.learning import run
        record, _ = run(spec['study'], seed, method, payload['coupling'],
            spec['budget']//2000, output, configuration=payload['configuration']['controlled'],
            prepared_output=True)
        return record['steps'], 'completed_controlled_updates'
    if spec["backend"] == "football":
        from .experiments.football import run_suite
        record = payload['configuration']['scientific_configuration']
        results = run_suite(algo=method,update_order="shuffle",task=spec["task"],seed=seed,
            total_env_steps=spec["budget"],num_workers=spec["threads"],num_eval_rollouts=20,
            eval_interval_steps=spec["eval_interval_steps"],save_interval_steps=500000,
            cuda=cuda,results_subdir=spec["id"],experiment_name_prefix=spec["id"],
            model_dir=None,resume_offset_steps=0,resolved_scientific=record)
        if len(results) != 1:
            raise ValueError('A serialized GRF plan must produce exactly one result.')
        return int(next(iter(results.values()))['actual_steps']), 'observed_grf_global_step'
    if spec.get("official_faithful"):
        from .integrations.a2po_official.smac_runner import run_resolved_a2po_smac
        return run_resolved_a2po_smac(payload['configuration'], method, output)
    if spec['backend'] in {'smac', 'mainmap'}:
        from .envs.smac import get_smac_task
        task = get_smac_task(spec['task'], partition=spec['partition'])
    elif spec['backend'] == 'mamujoco':
        from .envs.ma_mujoco import get_mamujoco_task
        task = get_mamujoco_task(spec['task'], spec['partition'])
    main,algo,env = (deepcopy(payload["configuration"][k]) for k in ["main_args","algo_args","env_args"])
    algo["logger"]["log_dir"] = str(output)
    if spec["backend"] == "mamujoco":
        from .integrations.harl.mamujoco_compat import install_mamujoco_compat
        install_mamujoco_compat()
    if spec["backend"] == "factored":
        from .experiments.factored import TOY_TASKS
        from .integrations.harl.rooted_forest_toy import RootedForestToyHARunner
        runner = RootedForestToyHARunner(main,algo,env,dag_path=TOY_TASKS[spec["graph_type"]]["dag_path"],
            variance_log_interval=spec["eval_interval_steps"],variance_output_path=output/"diagnostics.csv",
            factor_strategy="predecessor" if method=="happo" else "ancestor")
    elif spec["backend"] == "mainmap":
        from .studies.mainmap.count_mask_runner import CountMaskRunner
        from .studies.mainmap.count_mask import canonical_bytes
        from .utils.dag_utils import sample_topological_order
        import random
        schedule = task.load_schedule()
        rng = random.Random(seed + 1000003)
        sweeps = spec["budget"] // (spec["threads"] * spec["rollout_length"])
        orders = [sample_topological_order(schedule.adjacency,rng=rng) for _ in range(sweeps)]
        order_path = output/"orders.json"
        order_path.write_bytes(canonical_bytes({"seed":seed,"orders":orders}))
        runner = CountMaskRunner(main,algo,env,arm=method,dag_path=task.dag_path,
            order_path=order_path,mask_seed=seed+2000003,audit_dir=output,
            variance_log_interval=spec["eval_interval_steps"],variance_output_path=output/"diagnostics.csv")
    elif method in {"rhappo","happo_random_topo","happo_random_all","rhappo_full_shuffle","rhappo_priority_desc"} or (
        method == 'happo' and algo['algo'].get('rhappo_order_strategy') == 'random_all'
    ):
        from .integrations.harl.rhappo_runner import RHAPPOHARunner
        runner=RHAPPOHARunner(main,algo,env,dag_path=task.dag_path,
            factor_strategy="predecessor" if method.startswith("happo") else "ancestor",
            variance_log_interval=spec["eval_interval_steps"],variance_output_path=output/"diagnostics.csv")
    elif method=="clip_happo":
        from .integrations.harl.clip_happo_runner import ClipHAPPOHARunner
        runner=ClipHAPPOHARunner(main,algo,env)
    elif method=="r_clip_happo":
        from .integrations.harl.r_clip_happo_runner import RClipHAPPOHARunner
        runner=RClipHAPPOHARunner(main,algo,env,dag_path=task.dag_path,
            variance_log_interval=spec["eval_interval_steps"],variance_output_path=output/"diagnostics.csv")
    else:
        from .integrations.harl.bootstrap import ensure_harl_on_path
        ensure_harl_on_path()
        from harl.runners import RUNNER_REGISTRY
        runner=RUNNER_REGISTRY["happo"](main,algo,env)
    try: runner.run()
    finally: runner.close()
    per_update = algo['train']['episode_length'] * algo['train']['n_rollout_threads']
    if hasattr(runner, '_total_env_steps'):
        return int(runner._total_env_steps), 'runner_counter'
    return int(algo['train']['num_env_steps']) // per_update * per_update, 'completed_harl_loop_budget'


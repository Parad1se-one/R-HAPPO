"""Portable single-run adapter around the unchanged controlled-study kernels.

This writes NEW outputs only and does not resume or replace archived studies.
All source training, sampler, optimizer and evaluation functions are retained.
Full cohort diagnostics/receipt orchestration from the private workspace are
not claimed to be reproduced by this minimal adapter.
"""
import argparse
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from rhappo.studies.coparent.tabular_ppo import Config, Trainer
from rhappo.studies.coparent.exact_oracle import dynamic_program
from rhappo.studies.graph_errors.core import ARMS, GraphTrainer


def run(study, seed, arm, kappa, updates, output, *, configuration=None, prepared_output=False):
    output = Path(output)
    if prepared_output:
        if not (output/'resolved_run.json').is_file():
            raise ValueError('Prepared output requires a resolved run receipt.')
    else:
        output.mkdir(parents=True, exist_ok=False)
    cfg = Config(**configuration) if configuration is not None else Config(updates=updates)
    if cfg.updates != updates:
        raise ValueError('Controlled update count differs from the serialized plan.')
    if study == 'coparent':
        if arm not in ['full','ancestor','dag_safe']:
            raise ValueError('invalid co-parent arm')
        trainer = Trainer(seed,kappa,arm,cfg)
    else:
        if arm not in ARMS or kappa != .8:
            raise ValueError('graph-error protocol requires kappa=.8 and a valid arm')
        trainer = GraphTrainer(seed,kappa,arm,cfg)
    rows = [{'step':0,'return_normalized':dynamic_program(trainer.actors,kappa,cfg.gamma)['return_normalized']}]
    digests = []
    for update in range(1,updates+1):
        batch = trainer.collect(); trainer.update(batch)
        digests.append(trainer.digest(batch))
        if update % 5 == 0 or update == updates:
            rows.append({'step':update*cfg.n_envs*cfg.rollout_steps_per_env,'return_normalized':
                dynamic_program(trainer.actors,kappa,cfg.gamma)['return_normalized']})
    with (output/'evaluations.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['step','return_normalized'])
        writer.writeheader(); writer.writerows(rows)
    (output/'update_digests.json').write_text(json.dumps(digests,indent=2)+'\n')
    record={'study':study,'seed':seed,'arm':arm,'kappa':kappa,'config':asdict(cfg),
            'steps':updates*cfg.n_envs*cfg.rollout_steps_per_env,'endpoint_mean_last5':sum(r['return_normalized'] for r in rows[-5:])/len(rows[-5:])}
    (output/'run.json').write_text(json.dumps(record,indent=2)+'\n')
    return record,digests


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',choices=['coparent','graph_errors'],required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arm',required=True)
    p.add_argument('--kappa',type=float,default=.8)
    p.add_argument('--updates',type=int,choices=[100,500],default=100)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result,_=run(a.study,a.seed,a.arm,a.kappa,a.updates,a.output)
    print(json.dumps(result,indent=2))

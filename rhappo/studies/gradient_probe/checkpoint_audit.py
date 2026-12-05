"""Frozen-model independent old-policy rollout gradient audit.

One new fitting rollout defines a full-factor, fresh-Adam probe update. The
learned critic is frozen. All candidate gradients use the same fixed new/old
policies and fitted normalization; none changes parameters on held-out data.
This is not a reconstruction of historical Adam states or a true-bias oracle.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from rhappo.studies.gradient_probe.audit_core import VectorMoments,clipped_objective,factors_from_masks,flatten_gradients,gradient_comparison,weight_statistics
from rhappo.studies.mainmap.count_mask import masks_for_order,sha
from rhappo.studies.mainmap.snapshot_state import restore_normalizer
from rhappo.experiments.smac import configure_smac_harl_args
from rhappo.envs.smac import get_smac_task
from rhappo.integrations.harl.rhappo_runner import RHAPPOHARunner,_t2n
from rhappo.utils.dag_utils import sample_topological_order
from harl.common.buffers.on_policy_actor_buffer import OnPolicyActorBuffer
from harl.common.buffers.on_policy_critic_buffer_fp import OnPolicyCriticBufferFP
from harl.utils.envs_tools import make_train_env


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def tensor_hash(actors):
    digest=hashlib.sha256()
    for actor in actors:
        for key,value in sorted(actor.actor.state_dict().items()):
            digest.update(key.encode());digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def evaluate(actor,buffer):
    n=len(buffer.actions)*buffer.n_rollout_threads
    return actor.evaluate_actions(
        buffer.obs[:-1].reshape(n,-1),buffer.rnn_states[0],
        buffer.actions.reshape(n,-1),buffer.masks[:-1].reshape(n,1),
        None if buffer.available_actions is None else buffer.available_actions[:-1].reshape(n,-1),
        buffer.active_masks[:-1].reshape(n,1))[0]


def fresh_buffers(runner):
    config={**runner.algo_args['train'],**runner.algo_args['model']}
    runner.actor_buffer=[OnPolicyActorBuffer(config,runner.envs.observation_space[i],runner.envs.action_space[i]) for i in range(runner.num_agents)]
    runner.critic_buffer=OnPolicyCriticBufferFP({**config,**runner.algo_args['algo']},runner.envs.share_observation_space[0],runner.num_agents)


def collect(runner,seed,actors):
    # Different environment seed space for fitting and every held-out batch.
    runner.envs.close()
    runner.envs=make_train_env('smac',seed,runner.algo_args['train']['n_rollout_threads'],runner.env_args)
    runner.actor=actors
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    fresh_buffers(runner);runner.warmup();runner.prep_rollout()
    horizon=runner.algo_args['train']['episode_length']
    for step in range(horizon):
        values,actions,logs,rnn,critic_rnn=runner.collect(step)
        obs,share,rewards,dones,infos,available=runner.envs.step(actions)
        runner.insert((obs,share,rewards,dones,infos,available,values,actions,logs,rnn,critic_rnn))
    runner.compute()
    raw=runner.critic_buffer.returns[:-1]-runner.value_normalizer.denormalize(runner.critic_buffer.value_preds[:-1])
    active=np.stack([b.active_masks[:-1] for b in runner.actor_buffer],axis=2)
    assert raw.shape==active.shape
    return raw,active


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--cpu',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    checkpoint=args.checkpoint.resolve()
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(checkpoint.glob('*.pt'))}
    assert len([f for f in before if f.startswith('actor_agent')])==27
    batches=2 if args.smoke else 16
    null_draws=3 if args.smoke else 32
    horizon=20 if args.smoke else 160
    threads=2 if args.smoke else 20
    fit_seed=8102500+args.seed*100000
    config=dict(status='SEALED_BEFORE_FITTING',smoke=args.smoke,batches=batches,null_draws=null_draws,
                horizon=horizon,threads=threads,fit_seed=fit_seed,heldout_seeds=[fit_seed+1000000*(b+1) for b in range(batches)],
                device='cpu' if args.cpu else 'cuda',
                checkpoint=str(checkpoint),checkpoint_sha256=before,critic='learned snapshot frozen',
                optimizer='fresh Adam state for one full-factor probe update, not recovered historical state',
                normalizer='one frozen training-rollout mean/std, reused unchanged on heldout buffers',
                parameter_gradient='positive clipped surrogate; before entropy and gradient norm clipping',
                covariance_unit='independent old-policy buffer mean gradient; no iid-timestep inference',
                true_bias_oracle=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    (args.out/'sealed_protocol.json').write_text(json.dumps(config,indent=2))
    task=get_smac_task()
    main_args,algo,env=configure_smac_harl_args(algo_name='happo',task_spec=task,seed=args.seed,
        total_env_steps=horizon*threads,log_interval=10000,n_rollout_threads=threads,use_eval=False,cuda=not args.cpu,
        update_order='random_topo',exp_name=f'checkpoint_audit_{args.seed}',model_dir=None)
    algo['train']['episode_length']=horizon
    algo['logger']['log_dir']=str(args.out/'artifacts')
    normalizer_path=checkpoint/'value_norm_aux.pt'
    if not normalizer_path.exists():normalizer_path=checkpoint/'value_normalizer.pt'
    saved_norm=torch.load(normalizer_path,map_location='cpu',weights_only=True)
    if set(saved_norm)!={'running_mean','running_mean_sq','debiasing_term'}:
        raise ValueError('Historical ValueNorm statistics absent; refusing to fabricate default learned normalization')
    runner=RHAPPOHARunner(main_args,algo,env,dag_path=task.dag_path,factor_strategy='predecessor',variance_output_path=args.out/'unused.csv')
    for agent in range(27):
        state=torch.load(checkpoint/f'actor_agent{agent}.pt',map_location=runner.device,weights_only=True)
        runner.actor[agent].actor.load_state_dict(state)
    runner.critic.critic.load_state_dict(torch.load(checkpoint/'critic_agent.pt',map_location=runner.device,weights_only=True))
    restore_normalizer(runner.value_normalizer,saved_norm)
    assert runner.state_type=='FP' and runner.value_normalizer is not None
    assert all(actor.clip_param==.05 for actor in runner.actor)
    critic_before=copy.deepcopy(runner.critic.critic.state_dict())
    value_before=copy.deepcopy(runner.value_normalizer.state_dict())
    order=sample_topological_order(runner.schedule_spec.adjacency,rng=random.Random(args.seed+4102500))
    candidate_sets={}
    for position,agent in enumerate(order):
        semantic=tuple(j for j in order[:position] if j in runner.schedule_spec.ancestors[agent])
        candidates=[('full',tuple(order[:position])),('semantic',semantic)]
        for draw in range(null_draws):
            mask=masks_for_order(order,runner.schedule_spec.ancestors,arm='random',mask_seed=args.seed+5102500,sweep=draw)[agent]
            candidates.append((f'random_{draw:02}',mask))
        candidate_sets[agent]=candidates
    (args.out/'mask_manifest.json').write_text(json.dumps(dict(order=order,candidates=candidate_sets,sha256=sha(candidate_sets)),indent=2))
    started=time.monotonic()
    try:
        old=copy.deepcopy(runner.actor)
        new=runner.actor
        old_hash=tensor_hash(old)
        raw,active=collect(runner,fit_seed,old)
        mu=float(raw[active>0].mean());std=float(raw[active>0].std()+1e-5)
        adv=(raw-mu)/std
        runner.actor=new;runner.prep_training()
        factor=np.ones((horizon,threads,1),dtype=np.float32)
        for agent in order:
            buffer=runner.actor_buffer[agent]
            buffer.update_factor(factor)
            new[agent].train(buffer,adv[:,:,agent].copy(),'FP')
            with torch.no_grad():
                ratio=torch.exp(evaluate(new[agent],buffer)-torch.as_tensor(buffer.action_log_probs.reshape(-1,1),device=runner.device))
                factor=factor*_t2n(ratio).reshape(horizon,threads,1)
        new_hash=tensor_hash(new)
        for p in new:
            for parameter in p.actor.parameters():parameter.grad=None
        states={(agent,name):VectorMoments() for agent in order for name,mask in candidate_sets[agent]}
        gap_states={(agent,name):VectorMoments() for agent in order for name,mask in candidate_sets[agent] if name!='full'}
        metrics=[];surrogate=[];gate_rows=[]
        maximum_denominator_error=0
        for batch in range(batches):
            raw,active=collect(runner,config['heldout_seeds'][batch],old)
            adv=(raw-mu)/std
            all_ratios=[]
            with torch.no_grad():
                for agent in range(27):
                    buffer=runner.actor_buffer[agent]
                    old_log=evaluate(old[agent],buffer)
                    stored=torch.as_tensor(buffer.action_log_probs.reshape(-1,1),device=runner.device)
                    error=float((old_log-stored).abs().max().cpu())
                    maximum_denominator_error=max(error,maximum_denominator_error)
                    # Whole reset-origin sequence reconstructs recurrent histories.
                    assert error<2e-5,(agent,error)
                    new_log=evaluate(new[agent],buffer)
                    all_ratios.append(_t2n(torch.exp(new_log-stored)).reshape(-1))
            ratios=np.stack(all_ratios,axis=1)
            for agent in order:
                buffer=runner.actor_buffer[agent]
                candidates=candidate_sets[agent]
                factors=factors_from_masks(ratios,[mask for name,mask in candidates])
                active_agent=active[:,:,agent].reshape(-1)
                adv_agent=adv[:,:,agent].reshape(-1)
                logs=evaluate(new[agent],buffer)
                old_logs=torch.as_tensor(buffer.action_log_probs.reshape(-1,1),device=runner.device)
                rho=torch.exp(logs-old_logs)
                a=torch.as_tensor(adv_agent[:,None],dtype=torch.float32,device=runner.device)
                valid=torch.as_tensor(active_agent[:,None],dtype=torch.float32,device=runner.device)
                score=torch.minimum(rho*a,torch.clamp(rho,.95,1.05)*a)
                denominator=valid.sum()
                assert denominator>0
                parameters=list(new[agent].actor.parameters())
                full_grad=None
                for candidate_index,(name,mask) in enumerate(candidates):
                    f=torch.as_tensor(factors[candidate_index,:,None],dtype=torch.float32,device=runner.device)
                    objective=clipped_objective(rho,a,f,valid)
                    derivatives=torch.autograd.grad(objective,parameters,retain_graph=candidate_index<len(candidates)-1,allow_unused=True)
                    vector=flatten_gradients(parameters,derivatives)
                    states[agent,name].update(vector)
                    if name=='full':full_grad=vector
                    else:gap_states[agent,name].update(vector-full_grad)
                    stats=weight_statistics(factors[candidate_index],active_agent)
                    metrics.append(dict(batch=batch,agent=agent,candidate=name,retained_count=len(mask),**stats))
                    values=_t2n(f*score.detach()).reshape(-1)[active_agent>0]
                    surrogate.append(dict(batch=batch,agent=agent,candidate=name,count=len(values),mean=float(values.mean()),variance=float(values.var())))
                gate=((adv_agent>=0)&(ratios[:,agent]>1.05))|((adv_agent<0)&(ratios[:,agent]<.95))
                gate_rows.append(dict(batch=batch,agent=agent,true_gradient_gate_fraction=float(gate[active_agent>0].mean()),
                                      ratio_interval_exceedance_fraction=float((abs(ratios[:,agent]-1)>.05)[active_agent>0].mean())))
            print(f'completed {batch+1}/{batches} independent buffers',flush=True)
        comparisons=[];gradient_vectors={}
        for agent in order:
            full=states[agent,'full']
            for name,mask in candidate_sets[agent][1:]:
                comparison=gradient_comparison(full,states[agent,name])
                comparison.update(agent=agent,candidate=name,retained_count=len(mask),full_retained_count=order.index(agent),
                                  paired_gap_covariance_trace=gap_states[agent,name].covariance_trace)
                comparisons.append(comparison)
                gradient_vectors[f'agent{agent}_{name}_mean']=states[agent,name].mean
                gradient_vectors[f'agent{agent}_{name}_gap_mean']=gap_states[agent,name].mean
            gradient_vectors[f'agent{agent}_full_mean']=full.mean
        np.savez_compressed(args.out/'mean_gradient_vectors.npz',**gradient_vectors)
        write_csv(args.out/'checkpoint_gradient_audit.csv',comparisons)
        write_csv(args.out/'factor_statistics.csv',metrics)
        write_csv(args.out/'surrogate_moments.csv',surrogate)
        write_csv(args.out/'clipping_gate.csv',gate_rows)
        assert tensor_hash(old)==old_hash and tensor_hash(new)==new_hash
        assert all(torch.equal(v,runner.critic.critic.state_dict()[k]) for k,v in critic_before.items())
        assert all(torch.equal(v,runner.value_normalizer.state_dict()[k]) for k,v in value_before.items())
        assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(checkpoint.glob('*.pt'))}
        (args.out/'completion.json').write_text(json.dumps(dict(status='COMPLETE',smoke=args.smoke,batches=batches,null_draws=null_draws,
            comparisons=len(comparisons),elapsed_seconds=time.monotonic()-started,
            normalization_mean=mu,normalization_std=std,old_policy_sha256=old_hash,new_policy_sha256=new_hash,
            checkpoint_unchanged=True,critic_unchanged=True,normalizer_unchanged=True,
            maximum_recurrent_denominator_error=maximum_denominator_error),indent=2))
    finally:
        runner.close()


if __name__=='__main__':main()

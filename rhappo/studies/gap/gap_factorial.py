"""Exact finite-trajectory, fixed-fitted-model practical-gradient audit.

This is an evaluation-level factorial, not eight separately trained algorithms.
Full cell-specific population gradients are targets, not true return gradients.
Only independent batches estimate conditional gradient covariance. Reused data
errors are reported separately and include fitting adaptation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np


GAMMA=.95
LAMBDA=.95
EPS=.05
BITS=np.array(list(product((0,1),repeat=3)),dtype=int)
CONTEXT=np.stack([BITS[:,0],2*BITS[:,0]+BITS[:,1],2*BITS[:,0]+BITS[:,2]],axis=1)


def sigmoid(x):return 1/(1+np.exp(-x))


def old_policy():
    return .2*np.sin(np.arange(24).reshape(3,2,4)+.3)


def action_probabilities(theta):
    p=np.empty((2,8,3))
    for i in range(3):p[:,:,i]=sigmoid(theta[i,:,CONTEXT[:,i]].T)
    return np.prod(np.where(BITS[None,None,:,:]==1,p[:,:,None,:],1-p[:,:,None,:]),axis=-1)


class TinyGame:
    def __init__(self):
        old=old_policy()
        self.old=old
        self.action_prob=action_probabilities(old)
        reward=np.empty((8,8,3))
        transitions=np.empty((8,8,8))
        for s,state in enumerate(BITS):
            for a,action in enumerate(BITS):
                target=np.array([state[0],state[1]^action[0],state[2]^action[0]])
                reward[s,a]=(action==target)
                nxt=np.array([state[0]^action[0],state[1]^action[1]^state[0]^action[0],state[2]^action[2]^state[0]^action[0]])
                transitions[s,a]=np.prod(np.where(BITS==nxt,.97,.03),axis=1)
        self.rewards=reward
        self.transitions=transitions
        self.values=np.zeros((3,8,3))
        self.q=np.zeros((2,8,8,3))
        for t in (1,0):
            self.q[t]=reward+GAMMA*np.einsum('sak,ki->sai',transitions,self.values[t+1])
            self.values[t]=np.einsum('sa,sai->si',self.action_prob[t],self.q[t])
        s0,a0,s1,a1=np.indices((8,8,8,8)).reshape(4,-1)
        self.states=np.stack([s0,s1],axis=1)
        self.actions=np.stack([a0,a1],axis=1)
        self.weights=(self.action_prob[0,s0,a0]*transitions[s0,a0,s1]*self.action_prob[1,s1,a1]/8)
        self.team_rewards=reward[self.states,self.actions].mean(axis=-1)
        self.exact_joint=np.stack([self.q[t,self.states[:,t],self.actions[:,t]].mean(axis=-1)-self.values[t,self.states[:,t]].mean(axis=-1) for t in range(2)],axis=1)
        self.exact_local=np.stack([self.q[t,self.states[:,t],self.actions[:,t],2]-self.values[t,self.states[:,t],2] for t in range(2)],axis=1)
        self.old_p=np.empty((4096,2,3))
        self.contexts=CONTEXT[self.states]
        self.bits=BITS[self.actions]
        for i in range(3):
            for t in range(2):self.old_p[:,t,i]=sigmoid(old[i,t,self.contexts[:,t,i]])
        self.old_action=np.where(self.bits==1,self.old_p,1-self.old_p)
        assert abs(self.weights.sum()-1)<1e-12
        assert np.allclose(transitions.sum(axis=-1),1,atol=1e-12)

    def ratios(self,theta):
        p=np.empty_like(self.old_p)
        for i in range(3):
            for t in range(2):p[:,t,i]=sigmoid(theta[i,t,self.contexts[:,t,i]])
        ratios=np.where(self.bits==1,p,1-p)/self.old_action
        return ratios,p

    def gae(self,critic):
        r=self.team_rewards
        v=np.stack([critic[t,self.states[:,t]] for t in range(2)],axis=1)
        delta1=r[:,1]-v[:,1]
        delta0=r[:,0]+GAMMA*v[:,1]-v[:,0]
        return np.stack([delta0+GAMMA*LAMBDA*delta1,delta1],axis=1)

    def fit_critic(self,indices):
        returns=np.stack([self.team_rewards[:,0]+GAMMA*self.team_rewards[:,1],self.team_rewards[:,1]],axis=1)
        critic=np.zeros((2,8))
        for t in range(2):
            counts=np.bincount(self.states[indices,t],minlength=8)
            sums=np.bincount(self.states[indices,t],weights=returns[indices,t],minlength=8)
            critic[t]=sums/(counts+.001)
        return critic

    def gradients(self,theta,adv,clip,agent=2):
        ratios,p=self.ratios(theta)
        rho=ratios[:,:,agent]
        gate=np.ones_like(adv,dtype=bool) if not clip else ~(((adv>=0)&(rho>1+EPS))|((adv<0)&(rho<1-EPS)))
        base=rho*adv*gate*(self.bits[:,:,agent]-p[:,:,agent])
        full=np.prod(ratios[:,:,:agent],axis=-1)
        restricted=ratios[:,:,0] if agent else np.ones_like(full)
        if agent==1:restricted=ratios[:,:,0]
        values=[]
        for factor in (full,restricted):
            g=np.zeros((len(self.weights),8))
            for t in range(2):
                g[np.arange(len(g)),t*4+self.contexts[:,t,agent]]+=factor[:,t]*base[:,t]/2
            values.append(g)
        return values,gate,ratios

    def fit_actor(self,indices,adv):
        theta=self.old.copy()
        for i in range(3):
            for epoch in range(5):
                gradients,_,_=self.gradients(theta,adv,True,agent=i)
                theta[i]+=.05*gradients[0][indices].mean(axis=0).reshape(2,4)
        return theta

    def surrogate(self,theta,adv,clip,restricted):
        ratios,_=self.ratios(theta)
        rho=ratios[:,:,2]
        values=np.minimum(rho*adv,np.clip(rho,1-EPS,1+EPS)*adv) if clip else rho*adv
        factor=ratios[:,:,0] if restricted else ratios[:,:,0]*ratios[:,:,1]
        return (factor*values).mean(axis=1)


def oracle_checks(game):
    theta=game.old+np.linspace(-.8,.7,24).reshape(3,2,4)
    w=game.weights
    checks={'trajectory_probability_sum':float(w.sum())}
    for clip in (False,True):
        full=game.surrogate(theta,game.exact_local,clip,False)
        restricted=game.surrogate(theta,game.exact_local,clip,True)
        fm=float(w@full);rm=float(w@restricted)
        fv=float(w@(full-fm)**2);rv=float(w@(restricted-rm)**2)
        checks['local_clipped' if clip else 'local_unclipped']=dict(mean_gap=rm-fm,full_variance=fv,restricted_variance=rv)
        assert abs(rm-fm)<1e-10 and rv<=fv+1e-10
    g,_,_=game.gradients(theta,game.exact_joint,False)
    residual=float(np.linalg.norm(w@(g[0]-g[1])))
    checks['joint_unclipped_gradient_residual']=residual
    assert residual<1e-10
    # Independent finite differences of the expected clipped objective.
    g,_,_=game.gradients(theta,game.exact_joint,True)
    errors=[]
    for restricted in (False,True):
        analytic=w@g[int(restricted)]
        for index in range(8):
            plus=theta.copy();minus=theta.copy()
            plus[2,index//4,index%4]+=1e-6
            minus[2,index//4,index%4]-=1e-6
            fd=float(w@(game.surrogate(plus,game.exact_joint,True,restricted)-game.surrogate(minus,game.exact_joint,True,restricted)))/2e-6
            errors.append(abs(fd-analytic[index]))
    checks['finite_difference_max_error']=max(errors)
    assert max(errors)<1e-8
    g,_,_=game.gradients(game.old,game.exact_joint,True)
    checks['zero_displacement_sample_gradient_max_error']=float(np.max(abs(g[0]-g[1])))
    assert checks['zero_displacement_sample_gradient_max_error']==0
    # Original probability-parameter counterexample, separate from logit audit.
    binary={}
    for clipped in (False,True):
        f=r=0
        for a,b in product((0,1),repeat=2):
            weight=(.8 if a else .2)*(.8 if b else .2)
            removed=(.3/.8 if a else .7/.2)
            rho=.5/.8 if b else .5/.2
            advantage=b+2*a-2.4
            gate=not clipped or not ((advantage>=0 and rho>1.2) or (advantage<0 and rho<.8))
            grad=rho*advantage*(2 if b else -2)*gate
            f+=weight*removed*grad;r+=weight*grad
        binary[str(clipped)]=[f,r]
    assert np.allclose(binary['False'],[1,1],atol=1e-10)
    assert np.allclose(binary['True'],[1.98,1.28],atol=1e-10)
    checks['binary_probability_counterexample']=binary
    # Enumerated return equals DP value, independent of advantage implementation.
    expected=float(w@(game.team_rewards[:,0]+GAMMA*game.team_rewards[:,1]))
    checks['return_dp_enumeration_residual']=expected-float(game.values[0].mean())
    assert abs(checks['return_dp_enumeration_residual'])<1e-10
    checks['status']='PASS'
    return checks


def csv_write(path,rows):
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run_study(out,replicates=128,batches=16,n=128):
    out.mkdir(parents=True,exist_ok=False)
    game=TinyGame()
    controls=oracle_checks(game)
    (out/'oracle_checks.json').write_text(json.dumps(controls,indent=2))
    config=dict(outer_fits=replicates,independent_batches=batches,episodes_per_batch=n,
                train_episodes=n,seed_base=6102500,displacement_scales=[0,1,4],
                actor_epochs=5,actor_logit_lr=.05,critic_ridge=.001,
                gamma=GAMMA,gae_lambda=LAMBDA,clip=EPS,
                primary_scale=1,stress_scale=4,negative_control_scale=0,
                bootstrap_reps=20000,bootstrap_seed=20261027,
                parameters='Bernoulli logits, eight coordinates for target agent 2',
                reference='full population practical surrogate gradient conditional on fitted parameters',
                population_trajectories=4096,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                interpretation='tabular mechanism audit, not historical neural-task explanation or return benchmark')
    # Write prospective configuration before the first fitted sample is drawn.
    (out/'sealed_config.json').write_text(json.dumps(config,indent=2))
    rows=[];oracles=[];vector_rows=[]
    for fit in range(replicates):
        rng=np.random.default_rng(6102500+fit)
        train=rng.choice(4096,n,p=game.weights)
        independent=np.random.default_rng(7102500+fit).choice(4096,(batches,n),p=game.weights)
        critic=game.fit_critic(train)
        gae=game.gae(critic)
        mean=float(gae[train].mean());std=float(gae[train].std()+1e-5)
        gae=(gae-mean)/std
        exact=(game.exact_joint-mean)/std
        fitted=game.fit_actor(train,gae)
        for scale in (0,1,4):
            theta=game.old+scale*(fitted-game.old)
            for advantage,adv in [('exact_joint',exact),('GAE',gae)]:
                for clip in (0,1):
                    gs,gate,ratios=game.gradients(theta,adv,bool(clip))
                    population=[game.weights@g for g in gs]
                    oracle_gap=population[1]-population[0]
                    target=population[0]
                    oracles.append(dict(fit=fit,scale=scale,advantage=advantage,clip=clip,
                                        target=target.tolist(),restricted=population[1].tolist()))
                    for reuse in (0,1):
                        estimates=[g[train].mean(axis=0)[None,:] if reuse else g[independent].mean(axis=1) for g in gs]
                        signed=(estimates[1]-estimates[0]).mean(axis=0)
                        sample_gap_norms=np.linalg.norm(estimates[1]-estimates[0],axis=1)
                        errors=[e-target for e in estimates]
                        row=dict(fit=fit,scale=scale,advantage=advantage,clip=clip,reuse=reuse,
                                 conditional_gradient_gap_norm=float(np.linalg.norm(oracle_gap)),
                                 observed_mean_gap_norm=float(np.linalg.norm(signed)),
                                 mean_sample_gap_norm=float(sample_gap_norms.mean()),
                                 full_mse=float(np.mean(np.sum(errors[0]**2,axis=1))),
                                 restricted_mse=float(np.mean(np.sum(errors[1]**2,axis=1))),
                                 full_cov_trace='' if reuse else float(np.var(estimates[0],axis=0,ddof=1).sum()),
                                 restricted_cov_trace='' if reuse else float(np.var(estimates[1],axis=0,ddof=1).sum()),
                                 gae_l2_error=float(np.sqrt(np.sum(game.weights[:,None]*(gae-exact)**2)/2)),
                                 true_clip_gate_fraction=float(np.sum(game.weights[:,None]*(~gate))/2),
                                 ratio_outside_fraction=float(np.sum(game.weights[:,None]*(abs(ratios[:,:,2]-1)>EPS))/2),
                                 mean_abs_policy_logit_displacement=float(np.mean(abs(theta-game.old))),
                                 relative_gap='' if np.linalg.norm(target)<1e-6 else float(np.linalg.norm(oracle_gap)/np.linalg.norm(target)))
                        for factor_i,name in [(0,'full'),(1,'restricted')]:
                            factors=ratios[:,:,0]*ratios[:,:,1] if factor_i==0 else ratios[:,:,0]
                            row[name+'_population_ess_fraction']=float(np.mean([
                                (game.weights@factors[:,t])**2/(game.weights@factors[:,t]**2) for t in range(2)]))
                        for j in range(8):
                            row[f'gap_{j}']=float(signed[j])
                            row[f'full_error_{j}']=float(errors[0].mean(axis=0)[j])
                            row[f'restricted_error_{j}']=float(errors[1].mean(axis=0)[j])
                        rows.append(row)
        if (fit+1)%16==0:print(f'completed {fit+1}/{replicates} outer fits',flush=True)
    csv_write(out/'factorial_outer_fits.csv',rows)
    (out/'oracle_reference.json').write_text(json.dumps(oracles))
    bootstrap=np.random.default_rng(20261027).integers(0,replicates,size=(20000,replicates))
    summary=[]
    metrics=['conditional_gradient_gap_norm','observed_mean_gap_norm','mean_sample_gap_norm',
             'full_mse','restricted_mse','full_cov_trace','restricted_cov_trace',
             'gae_l2_error','true_clip_gate_fraction','ratio_outside_fraction']
    for scale,advantage,clip,reuse in product((0,1,4),('exact_joint','GAE'),(0,1),(0,1)):
        cell=[r for r in rows if (r['scale'],r['advantage'],r['clip'],r['reuse'])==(scale,advantage,clip,reuse)]
        s=dict(scale=scale,advantage=advantage,clip=clip,reuse=reuse,n_outer_fits=replicates)
        for metric in metrics:
            if cell[0][metric]=='':
                s[metric]=s[metric+'_ci_low']=s[metric+'_ci_high']='';continue
            values=np.array([r[metric] for r in cell])
            low,high=np.quantile(values[bootstrap].mean(axis=1),[.025,.975])
            s.update({metric:float(values.mean()),metric+'_ci_low':float(low),metric+'_ci_high':float(high)})
        vector=np.array([[r[f'gap_{j}'] for j in range(8)] for r in cell])
        s['norm_of_grand_mean_gap']=float(np.linalg.norm(vector.mean(axis=0)))
        summary.append(s)
    csv_write(out/'factorial_cells.csv',summary)
    interactions=[]
    by_key={(r['fit'],r['scale'],int(r['advantage']=='GAE'),r['clip'],r['reuse']):np.array([r[f'gap_{j}'] for j in range(8)]) for r in rows}
    for scale in (0,1,4):
        for axes in [(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]:
            effects=[]
            for fit in range(replicates):
                value=np.zeros(8)
                for bits in product((0,1),repeat=3):
                    sign=np.prod([1 if bits[a] else -1 for a in axes])
                    value+=sign*by_key[(fit,scale,*bits)]/2**(3-len(axes))
                effects.append(value)
            effects=np.array(effects)
            for j in range(8):
                vals=effects[:,j];low,high=np.quantile(vals[bootstrap].mean(axis=1),[.025,.975])
                interactions.append(dict(scale=scale,contrast='x'.join(['GAE','clip','reuse'][a] for a in axes),coordinate=j,
                                         signed_effect=float(vals.mean()),ci_low=float(low),ci_high=float(high)))
    csv_write(out/'factorial_interactions.csv',interactions)
    (out/'completion.json').write_text(json.dumps(dict(status='COMPLETE',outer_fits=replicates,cells=len(summary),
        per_fit_rows=len(rows),oracle_status=controls['status'],no_historical_source_modified=True),indent=2))
    print(out,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--outer-fits',type=int,default=128)
    parser.add_argument('--batches',type=int,default=16)
    parser.add_argument('--episodes',type=int,default=128)
    args=parser.parse_args()
    run_study(args.out,args.outer_fits,args.batches,args.episodes)

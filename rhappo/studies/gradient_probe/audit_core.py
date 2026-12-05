"""Streaming fixed-parameter gradient diagnostics, independent of HARL."""
from __future__ import annotations
import numpy as np


def clipped_objective(rho,advantage,factor,active,epsilon=.05):
    """Positive PPO surrogate, current-agent clipping only; predecessor fixed."""
    import torch
    count=active.sum()
    if float(count.detach().cpu())<=0:raise ValueError('empty active samples')
    values=torch.minimum(rho*advantage,torch.clamp(rho,1-epsilon,1+epsilon)*advantage)
    return (factor.detach()*values*active).sum()/count


class VectorMoments:
    """Covariance trace of independent batch-mean gradient vectors (ddof=1)."""
    def __init__(self):
        self.n=0
        self.mean=None
        self.m2=0.0

    def update(self,value):
        value=np.asarray(value,dtype=np.float64).reshape(-1)
        if not np.isfinite(value).all():raise ValueError('nonfinite gradient')
        self.n+=1
        if self.mean is None:
            self.mean=value.copy();return
        if self.mean.shape!=value.shape:raise ValueError('gradient dimension changed')
        difference=value-self.mean
        self.mean+=difference/self.n
        self.m2+=float(difference@(value-self.mean))

    @property
    def covariance_trace(self):
        if self.n<2:raise ValueError('at least two independent batches required')
        return max(0.0,self.m2/(self.n-1))


def weight_statistics(factor,active):
    selected=np.asarray(factor,dtype=float).reshape(-1)[np.asarray(active).reshape(-1)>0]
    if not len(selected):raise ValueError('empty active samples')
    if not np.isfinite(selected).all() or (selected<=0).any():raise ValueError('invalid factor')
    return dict(active_count=len(selected),factor_mean=float(selected.mean()),
                factor_second_moment=float(np.mean(selected**2)),
                factor_ess_fraction=float(selected.sum()**2/(len(selected)*np.sum(selected**2))),
                factor_p99=float(np.quantile(selected,.99)),factor_max=float(selected.max()))


def factors_from_masks(ratios,masks):
    ratios=np.asarray(ratios)
    if ratios.ndim!=2:raise ValueError('ratios must be samples x agents')
    factors=[]
    for retained in masks:
        if len(retained)!=len(set(retained)):raise ValueError('duplicate retained agent')
        factors.append(np.prod(ratios[:,list(retained)],axis=1) if retained else np.ones(len(ratios)))
    return np.asarray(factors)


def flatten_gradients(parameters,gradients):
    return np.concatenate([np.zeros(p.numel(),dtype=np.float64) if g is None else g.detach().cpu().numpy().astype(np.float64).reshape(-1)
                           for p,g in zip(parameters,gradients)])


def gradient_comparison(full,candidate,floor=1e-6):
    delta=candidate.mean-full.mean
    norm=float(np.linalg.norm(full.mean))
    other=float(np.linalg.norm(candidate.mean))
    return dict(batches=full.n,full_mean_gradient_norm=norm,candidate_mean_gradient_norm=other,
                mean_gradient_gap_norm=float(np.linalg.norm(delta)),
                gradient_gap_relative='' if norm<floor else float(np.linalg.norm(delta)/norm),
                gradient_cosine='' if min(norm,other)<floor else float(full.mean@candidate.mean/(norm*other)),
                full_covariance_trace=full.covariance_trace,candidate_covariance_trace=candidate.covariance_trace,
                full_to_candidate_covariance_ratio='' if candidate.covariance_trace<=0 else full.covariance_trace/candidate.covariance_trace)

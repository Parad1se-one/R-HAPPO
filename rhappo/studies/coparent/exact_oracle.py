"""Independent exact evaluation and structural audits, never training targets."""
import numpy as np
from .environment import BITS, H, kernel, nobs, obs_index
from .masks import ORDER, ARMS, retained
from .tabular_ppo import Config, sigmoid


def policy_arrays(actors, kappa):
    probs = np.empty((H, 16, 16, 4))
    for t in range(H):
        for i in range(4):
            p = sigmoid(actors[i][t*nobs(i, kappa)+obs_index(BITS, i, kappa)])
            probs[t, :, :, i] = np.where(BITS[None, :, i] == 1, p[:, None], 1-p[:, None])
    return probs, np.prod(probs, axis=-1)


def dynamic_program(actors, kappa, gamma=.99):
    trans, reward = kernel(kappa)
    probs, joint = policy_arrays(actors, kappa)
    q = np.empty((H, 16, 16))
    v = np.zeros((H+1, 16))
    for t in range(H-1, -1, -1):
        q[t] = reward + gamma*np.einsum('san,n->sa', trans, v[t+1])
        v[t] = np.sum(joint[t]*q[t], axis=-1)
    occupancy = np.empty((H, 16)); occupancy[0] = 1/16
    for t in range(H-1):
        occupancy[t+1] = np.einsum('s,sa,san->n', occupancy[t], joint[t], trans)
    return dict(q=q, v=v, probs=probs, joint=joint, occupancy=occupancy,
                return_normalized=float(v[0].mean()/sum(gamma**t for t in range(H))))


def sequential_advantages(q, old_joint):
    """A_i^sigma = E_old[Q | a_prefix,a_i] - E_old[Q | a_prefix]."""
    out = {}
    before = np.sum(old_joint*q, axis=-1)[..., None] * np.ones((1, 1, 16))
    for pos, actor in enumerate(ORDER):
        prefix = ORDER[:pos+1]
        after = np.empty_like(q)
        for a in range(16):
            match = np.all(BITS[:, prefix] == BITS[a, prefix], axis=-1)
            weights = old_joint[..., match]
            after[..., a] = np.sum(weights*q[..., match], axis=-1)/weights.sum(axis=-1)
        out[actor] = after-before
        before = after
    return out


def exact_audit(old, new, kappa, cfg=None):
    """Conditional (t,s) action covariance; not correlated trajectory variance."""
    cfg = cfg or Config()
    dp = dynamic_program(old, kappa, cfg.gamma)
    new_probs, _ = policy_arrays(new, kappa)
    ratio = new_probs/dp['probs']
    advantages = sequential_advantages(dp['q'], dp['joint'])
    records = []
    for i in ORDER:
        ai = advantages[i]
        pi = sigmoid(new[i][np.arange(H)[:, None]*nobs(i,kappa)+obs_index(BITS,i,kappa)[None,:]])
        score = BITS[None,None,:,i]-pi[:,:,None]
        for clipped in (False, True):
            r = ratio[...,i]
            gate = np.where(ai >= 0, r <= 1+cfg.clip, r >= 1-cfg.clip) if clipped else np.ones_like(r)
            base = np.minimum(r*ai, np.clip(r,1-cfg.clip,1+cfg.clip)*ai) if clipped else r*ai
            for arm in ARMS:
                factor = np.prod(ratio[...,list(retained(arm,i,kappa))],axis=-1)
                surrogate = factor*base
                gradient = factor*ai*r*gate*score
                sm = np.sum(dp['joint']*surrogate,axis=-1)
                gm = np.sum(dp['joint']*gradient,axis=-1)
                sv = np.sum(dp['joint']*surrogate**2,axis=-1)-sm**2
                gv = np.sum(dp['joint']*gradient**2,axis=-1)-gm**2
                for t in range(H):
                    for s in range(16):
                        records.append(dict(actor=i,clip=clipped,arm=arm,t=t,state=s,
                            surrogate_mean=float(sm[t,s]),surrogate_variance=float(max(0,sv[t,s])),
                            gradient_mean=float(gm[t,s]),gradient_covariance_trace=float(max(0,gv[t,s])),
                            state_occupancy=float(dp['occupancy'][t,s])))
    return records


def fixture(kappa):
    """Predefined deterministic nondegenerate policies, no outcome-based selection."""
    old, new = [], []
    for i in range(4):
        x = np.arange(H*nobs(i,kappa),dtype=float)
        theta = .31*np.sin(.7*x+.4*i) + .19*np.cos(.3*x+.2)
        old.append(theta)
        new.append(theta + .8*np.cos(.53*x+.8*i+.1))
    return old,new

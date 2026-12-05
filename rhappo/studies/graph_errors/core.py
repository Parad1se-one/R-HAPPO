"""Only assumed-graph factor selection differs from the sealed E4 trainer."""
from copy import deepcopy
import numpy as np
from rhappo.studies.coparent.masks import ORDER
from rhappo.studies.coparent.tabular_ppo import Trainer, action_probability, ppo_loss_grad

KAPPA = .8
GRAPHS = {
    'correct': ((0,2),(1,2)),
    'drop_02': ((1,2),),
    'drop_12': ((0,2),),
    'drop_both': (),
    'add_one': ((0,2),(1,2),(0,3)),
    'add_two': ((0,2),(1,2),(0,3),(3,2)),
}
ARMS = ('full',) + tuple(GRAPHS)


def safe_sets(edges):
    descendants = {i:{i} for i in ORDER}
    children = {i:[] for i in ORDER}
    for u,v in edges:
        if ORDER.index(u)>=ORDER.index(v):
            raise ValueError('Graph violates fixed topological order')
        children[u].append(v)
    for i in reversed(ORDER):
        for j in children[i]:
            descendants[i].update(descendants[j])
    return {i:tuple(j for j in ORDER[:ORDER.index(i)] if descendants[i]&descendants[j])
            for i in ORDER}


MASKS = {'full':{i:ORDER[:ORDER.index(i)] for i in ORDER}}
MASKS.update({a:safe_sets(g) for a,g in GRAPHS.items()})


def retained(arm, actor):
    return MASKS[arm][actor]


class GraphTrainer(Trainer):
    """Inherited sampling/state/RNG/Adam; update differs only in retained()."""
    def update(self, batch, audit=False):
        c = self.cfg
        idx = batch['indices'].reshape(-1, 4)
        actions = batch['actions'].reshape(-1, 4)
        old_prob = batch['old_prob'].reshape(-1, 4)
        adv = batch['advantages'].ravel()
        trace = []
        for actor in ORDER:
            keep = retained(self.arm, actor)
            factor = np.ones(len(adv))
            for previous in keep:
                factor *= (action_probability(self.actors[previous], idx[:, previous],
                                               actions[:, previous])/old_prob[:, previous])
            if audit:
                trace.append(dict(actor=actor, keep=keep, factor=factor.copy(),
                                  actors=deepcopy(self.actors), old_prob=old_prob.copy()))
            for _ in range(c.epochs):
                for mb in np.split(self.rng['shuffle'].permutation(len(adv)), c.minibatches):
                    _, grad, _, _ = ppo_loss_grad(self.actors[actor], idx[mb, actor],
                                                actions[mb, actor], old_prob[mb, actor],
                                                adv[mb], factor[mb], c)
                    self.actor_opt[actor].step(self.actors[actor], grad)
        vi = batch['critic_idx'].ravel()
        ret = batch['returns'].ravel()
        for _ in range(c.epochs):
            for mb in np.split(self.rng['shuffle'].permutation(len(adv)), c.minibatches):
                d = 2*c.value_coef*(self.critic[vi[mb]]-ret[mb])/len(mb)
                grad = np.bincount(vi[mb], weights=d, minlength=len(self.critic))
                self.critic_opt.step(self.critic, grad)
        self.update_number += 1
        return trace

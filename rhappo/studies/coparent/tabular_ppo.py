"""Sample-only centralized GAE and actor-outer sequential PPO in float64."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import numpy as np
from .environment import H, encode, local_rewards, nobs, obs_index, transition
from .masks import ORDER, retained


@dataclass(frozen=True)
class Config:
    horizon: int = 4
    n_envs: int = 20
    rollout_steps_per_env: int = 100
    updates: int = 100
    gamma: float = .99
    gae_lambda: float = .95
    lr: float = .003
    adam_beta1: float = .9
    adam_beta2: float = .999
    adam_eps: float = 1e-5
    epochs: int = 5
    minibatches: int = 4
    clip: float = .2
    entropy_coef: float = .01
    value_coef: float = .5
    max_grad_norm: float = 10.
    advantage_eps: float = 1e-8
    init_std: float = .1


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def action_probability(logits, idx, actions):
    p = sigmoid(logits[idx])
    return np.where(actions == 1, p, 1-p)


class Adam:
    def __init__(self, shape, cfg):
        self.m = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros(shape, dtype=np.float64)
        self.t = 0
        self.cfg = cfg

    def step(self, params, grad):
        c = self.cfg
        norm = np.linalg.norm(grad)
        if norm > c.max_grad_norm:
            grad = grad * (c.max_grad_norm / norm)
        self.t += 1
        self.m *= c.adam_beta1
        self.m += (1-c.adam_beta1)*grad
        self.v *= c.adam_beta2
        self.v += (1-c.adam_beta2)*grad*grad
        m = self.m / (1-c.adam_beta1**self.t)
        v = self.v / (1-c.adam_beta2**self.t)
        params -= c.lr * m / (np.sqrt(v) + c.adam_eps)


def ppo_loss_grad(logits, idx, actions, old_prob, advantages, factor, cfg):
    """Descent gradient of -factor*clipped-surrogate - entropy coefficient*H."""
    z = logits[idx]
    p = sigmoid(z)
    prob = np.where(actions == 1, p, 1-p)
    ratio = prob / old_prob
    clipped = np.clip(ratio, 1-cfg.clip, 1+cfg.clip)
    gate = np.where(advantages >= 0, ratio <= 1+cfg.clip, ratio >= 1-cfg.clip)
    objective = np.minimum(ratio*advantages, clipped*advantages)*factor
    entropy = np.logaddexp(0, z) - p*z
    loss = -np.mean(objective) - cfg.entropy_coef*np.mean(entropy)
    dlogit = (-factor*advantages*ratio*gate*(actions-p)
              + cfg.entropy_coef*z*p*(1-p)) / len(idx)
    grad = np.bincount(idx, weights=dlogit, minlength=len(logits))
    return loss, grad, ratio, gate


def gae(rewards, values, gamma, lam):
    """Every row is one complete H=4 episode; no cross-episode bootstrap."""
    adv = np.zeros_like(rewards)
    carry = np.zeros(len(rewards))
    for t in range(rewards.shape[1]-1, -1, -1):
        nxt = values[:, t+1] if t+1 < rewards.shape[1] else 0.
        carry = rewards[:, t] + gamma*nxt-values[:, t] + gamma*lam*carry
        adv[:, t] = carry
    return adv, adv+values


def sample_episodes(actors, kappa, initial_rng, action_rng, noise_rng, episodes,
                    n_envs=20):
    """Collect complete episodes in groups of n_envs synchronous environments."""
    if episodes % n_envs:
        raise ValueError('episodes must be divisible by n_envs')
    states = np.empty((episodes, H, 4), dtype=np.int64)
    actions = np.empty_like(states)
    rewards = np.empty((episodes, H), dtype=np.float64)
    old_prob = np.empty_like(states, dtype=np.float64)
    for start in range(0, episodes, n_envs):
        sl = slice(start, start+n_envs)
        s = initial_rng.integers(0, 2, (n_envs, 4), dtype=np.int64)
        for t in range(H):
            p = np.column_stack([sigmoid(actors[i][t*nobs(i, kappa)+obs_index(s, i, kappa)])
                                 for i in range(4)])
            a = (action_rng.random((n_envs, 4)) < p).astype(np.int64)
            states[sl, t] = s
            actions[sl, t] = a
            old_prob[sl, t] = np.where(a == 1, p, 1-p)
            rewards[sl, t] = local_rewards(s, a, kappa).mean(axis=-1)
            s = transition(s, a, kappa, noise_rng.random((n_envs, 5)))
    times = np.broadcast_to(np.arange(H)[None, :], (episodes, H))
    indices = np.stack([times*nobs(i, kappa)+obs_index(states, i, kappa)
                        for i in range(4)], axis=-1)
    critic_idx = times*16+encode(states)
    return dict(states=states, actions=actions, rewards=rewards, old_prob=old_prob,
                indices=indices, critic_idx=critic_idx)


class Trainer:
    def __init__(self, seed, kappa, arm, cfg=None):
        self.cfg = cfg or Config()
        self.seed, self.kappa, self.arm = seed, kappa, arm
        streams = np.random.SeedSequence(seed).spawn(5)
        self.rng = {key: np.random.default_rng(ss) for key, ss in
                    zip(('init', 'initial', 'action', 'noise', 'shuffle'), streams)}
        self.actors = [self.rng['init'].normal(0, self.cfg.init_std, H*nobs(i, kappa))
                       for i in range(4)]
        self.critic = np.zeros(H*16, dtype=np.float64)
        self.actor_opt = [Adam(x.shape, self.cfg) for x in self.actors]
        self.critic_opt = Adam(self.critic.shape, self.cfg)
        self.update_number = 0

    def collect(self):
        c = self.cfg
        batch = sample_episodes(self.actors, self.kappa, self.rng['initial'],
                                self.rng['action'], self.rng['noise'],
                                c.n_envs*c.rollout_steps_per_env//H, c.n_envs)
        adv, returns = gae(batch['rewards'], self.critic[batch['critic_idx']],
                           c.gamma, c.gae_lambda)
        mean, std = float(adv.mean()), float(adv.std(ddof=0))
        batch.update(advantages=(adv-mean)/(std+c.advantage_eps), returns=returns,
                     adv_mean=mean, adv_std=std)
        return batch

    def update(self, batch, audit=False):
        c = self.cfg
        idx = batch['indices'].reshape(-1, 4)
        actions = batch['actions'].reshape(-1, 4)
        old_prob = batch['old_prob'].reshape(-1, 4)
        adv = batch['advantages'].ravel()
        trace = []
        for actor in ORDER:
            keep = retained(self.arm, actor, self.kappa)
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

    def state(self):
        return deepcopy(dict(seed=self.seed, kappa=self.kappa, arm=self.arm,
            config=asdict(self.cfg), actors=self.actors, critic=self.critic,
            actor_opt=[dict(m=o.m, v=o.v, t=o.t) for o in self.actor_opt],
            critic_opt=dict(m=self.critic_opt.m, v=self.critic_opt.v, t=self.critic_opt.t),
            rng={k:r.bit_generator.state for k,r in self.rng.items()},
            update_number=self.update_number))

    @classmethod
    def restore(cls, state):
        s = deepcopy(state)
        obj = cls(s['seed'], s['kappa'], s['arm'], Config(**s['config']))
        obj.actors, obj.critic = s['actors'], s['critic']
        for opt, saved in zip(obj.actor_opt+[obj.critic_opt], s['actor_opt']+[s['critic_opt']]):
            opt.m, opt.v, opt.t = saved['m'], saved['v'], saved['t']
        for key, saved in s['rng'].items():
            obj.rng[key].bit_generator.state = saved
        obj.update_number = s['update_number']
        return obj

    def digest(self, batch):
        """Bitwise per-update control check, excluding only the arm label."""
        h = hashlib.sha256()
        for key in ('states','actions','rewards','old_prob','advantages','returns'):
            h.update(np.ascontiguousarray(batch[key]).tobytes())
        for x in self.actors+[self.critic]:
            h.update(x.tobytes())
        for opt in self.actor_opt+[self.critic_opt]:
            h.update(opt.m.tobytes()); h.update(opt.v.tobytes())
            h.update(str(opt.t).encode())
        h.update(json.dumps({k:r.bit_generator.state for k,r in self.rng.items()},
                            sort_keys=True).encode())
        return h.hexdigest()

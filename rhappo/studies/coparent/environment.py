"""Four-bit finite-horizon environment; no training oracle access."""
import numpy as np

H = 4
ETA = .03
BITS = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(np.int64)


def encode(bits):
    return np.asarray(bits) @ (1 << np.arange(4))


def obs_index(states, actor, kappa):
    s = np.asarray(states)
    if actor != 2:
        return s[..., actor]
    return s[..., 2] + 2 * s[..., 0] + (4 * s[..., 1] if kappa > 0 else 0)


def nobs(actor, kappa):
    return (8 if kappa > 0 else 4) if actor == 2 else 2


def local_rewards(s, a, kappa):
    s, a = np.broadcast_arrays(s, a)
    r = (s == a).astype(np.float64)
    target = s[..., 2] ^ a[..., 0]
    r[..., 2] = ((1-kappa) * (a[..., 2] == target)
                 + kappa * (a[..., 2] == (target ^ a[..., 1])))
    return r


def next_base(s, a, b):
    z = s ^ a
    z[..., 2] = (s[..., 2] ^ a[..., 2] ^ s[..., 0] ^ a[..., 0]
                  ^ (b & (s[..., 1] ^ a[..., 1])))
    return z


def transition(s, a, kappa, noise_uniform):
    """Five independent uniforms per row: epsilon_0..3, then local b."""
    b = (noise_uniform[..., 4] < kappa).astype(np.int64)
    return next_base(s, a, b) ^ (noise_uniform[..., :4] < ETA).astype(np.int64)


def kernel(kappa):
    s = np.broadcast_to(BITS[:, None, :], (16, 16, 4))
    a = np.broadcast_to(BITS[None, :, :], (16, 16, 4))
    p = np.zeros((16, 16, 16), dtype=np.float64)
    for b, weight in ((0, 1-kappa), (1, kappa)):
        base = next_base(s, a, np.full((16, 16), b, dtype=np.int64))
        equal = base[:, :, None, :] == BITS[None, None, :, :]
        p += weight * np.prod(np.where(equal, 1-ETA, ETA), axis=-1)
    return p, local_rewards(s, a, kappa).mean(axis=-1)

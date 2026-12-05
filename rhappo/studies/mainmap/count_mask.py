"""Data-independent matched-size masks; no global RNG mutations."""
import hashlib
import json
import random


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def sha(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def masks_for_order(order, ancestors, *, arm, mask_seed, sweep):
    if sorted(order) != list(range(len(ancestors))):
        raise ValueError('order must be a permutation')
    if arm not in ('full', 'semantic', 'random'):
        raise ValueError(arm)
    selected = {}
    for position, agent in enumerate(order):
        predecessors = order[:position]
        semantic = set(ancestors[agent])
        if not semantic.issubset(predecessors):
            raise ValueError('legal ancestor-before-descendant order required')
        if arm == 'full':
            retained = tuple(predecessors)
        elif arm == 'semantic':
            retained = tuple(j for j in predecessors if j in semantic)
        else:
            # Reconstructible for arbitrary sweep; adding diagnostics or resuming
            # does not advance a shared stream or change future masks.
            key = f'{mask_seed}:{sweep}:{agent}'.encode()
            seed = int.from_bytes(hashlib.sha256(key).digest()[:16], 'big')
            chosen = set(random.Random(seed).sample(predecessors, len(semantic)))
            retained = tuple(j for j in predecessors if j in chosen)
        assert len(set(retained)) == len(retained)
        assert set(retained).issubset(predecessors)
        if arm != 'full':
            assert len(retained) == len(semantic)
        selected[agent] = retained
    return selected


def propagation_from_masks(masks):
    targets = {j: [] for j in masks}
    for i, retained in masks.items():
        for j in retained:
            targets[j].append(i)
    return targets

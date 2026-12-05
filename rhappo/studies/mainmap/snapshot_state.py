"""Lossless export of live ValueNorm tensors without changing its computation.

Stock HARL loses Parameter registration when constructing CUDA tensors via
Parameter(...).to(cuda). Keep its numerical implementation frozen; export the
three live attributes explicitly as an auxiliary checkpoint.
"""
NORMALIZER_KEYS=('running_mean','running_mean_sq','debiasing_term')


def normalizer_snapshot(normalizer):
    return {key:getattr(normalizer,key).detach().cpu().clone() for key in NORMALIZER_KEYS}


def restore_normalizer(normalizer,state):
    import torch
    if set(state)!=set(NORMALIZER_KEYS):
        raise ValueError('Missing learned ValueNorm statistics: never use default zero statistics')
    with torch.no_grad():
        for key in NORMALIZER_KEYS:
            target=getattr(normalizer,key)
            source=state[key].to(device=target.device,dtype=target.dtype)
            if source.shape!=target.shape:raise ValueError('ValueNorm shape mismatch')
            if not torch.isfinite(source).all():raise ValueError('ValueNorm nonfinite snapshot')
            target.copy_(source)

"""Retained predecessors, ordered exactly as the update sequence."""
ORDER = (0, 3, 1, 2)
ARMS = ('full', 'ancestor', 'dag_safe')


def retained(arm, actor, kappa):
    if arm not in ARMS:
        raise ValueError(arm)
    predecessors = ORDER[:ORDER.index(actor)]
    if arm == 'full':
        return predecessors
    ancestors = {0: (), 3: (), 1: (), 2: (0, 1) if kappa > 0 else (0,)}
    if arm == 'dag_safe' and kappa > 0 and actor == 1:
        return (0,)
    return ancestors[actor]

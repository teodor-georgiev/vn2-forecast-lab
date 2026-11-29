"""Score a fixed policy across all CV scenarios in one causal stock-flow pass."""
import numpy as np
from .config import HOLDING_COST, SHORTAGE_COST


def scenario_arrays(scenarios):
    demand = np.stack([d for d, _ in scenarios], axis=1).astype(float)
    opening = tuple(np.stack([state[k] for _, state in scenarios]).astype(float) for k in range(3))
    if demand.ndim != 3 or demand.shape[0] != 8 or any(a.shape != demand.shape[1:] for a in opening):
        raise ValueError('invalid scenario geometry')
    if not np.isfinite(demand).all() or np.any(demand < 0) or any(not np.isfinite(a).all() or np.any(a < 0) for a in opening):
        raise ValueError('invalid scenario values')
    return demand, opening


def score_scenarios(target, demand, opening, projected=None):
    """Score all scenarios in one causal stock-flow pass; order before demand."""
    target = np.asarray(target, dtype=float)
    if target.shape != (6, demand.shape[-1]) or not np.isfinite(target).all():
        raise ValueError('invalid targets')
    if projected is not None:
        projected = np.maximum(np.asarray(projected, dtype=float), 0)
        if projected.shape != (*target.shape, 3) or not np.isfinite(projected).all():
            raise ValueError('invalid projections')
    oh, a0, a1 = opening
    holding = np.empty((demand.shape[1], 6))
    lost = np.empty_like(holding)
    for t in range(8):
        if t < 6:
            if projected is None:
                q = np.maximum(0, np.rint(target[t] - oh - a0 - a1))
            else:
                end1 = np.maximum(0, oh + a0 - projected[t, :, 0])
                end2 = np.maximum(0, end1 + a1 - projected[t, :, 1])
                q = np.maximum(0, np.rint(target[t] - end2))
        avail = oh + a0
        oh = np.maximum(0, avail - demand[t])
        if t >= 2:
            holding[:, t-2] = HOLDING_COST * oh.sum(axis=-1)
            lost[:, t-2] = np.maximum(0, demand[t] - avail).sum(axis=-1)
        if t < 6:
            a0, a1 = a1, q
        else:
            a0 = a1
    lost_sum = lost.sum(axis=1)
    demand_sum = demand[2:].sum(axis=-1).T.copy().sum(axis=1)
    fill = 1 - np.divide(lost_sum, demand_sum, out=np.zeros_like(lost_sum), where=demand_sum > 0)
    return {'cost': float(np.mean(holding.sum(axis=1) + SHORTAGE_COST * lost_sum)), 'fill': float(np.mean(fill))}

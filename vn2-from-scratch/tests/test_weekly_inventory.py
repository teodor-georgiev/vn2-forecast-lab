import numpy as np
from vn2_from_scratch.weekly_inventory import (
    ONES, schedules, scale_target, orders_for, select, forward_select, ledger
)
from vn2_from_scratch.simulator import simulate
from vn2_from_scratch.batch_policy import score_scenarios

def test_schedules_and_baseline():
    ss=schedules()
    assert len(ss)==729 and len(set(ss))==729 and ss[0]==ONES
    x=np.arange(12.).reshape(6,2)
    np.testing.assert_array_equal(scale_target(x,ONES),x)
    np.testing.assert_allclose(scale_target(x,(.85,1.,1.,1.,1.,1.))[0],.85*x[0])

def test_causal_orders_and_weekly_ledger():
    rng=np.random.default_rng(42)
    demand=rng.integers(0,8,(8,3)).astype(float)
    opening=tuple(rng.integers(0,5,3).astype(float) for _ in range(3))
    target=rng.uniform(0,15,(6,3))
    for fc in (None,rng.uniform(0,8,(6,3,3))):
        q=orders_for(target,fc,demand,opening)
        for t in range(6):
            altered=demand.copy(); altered[t:]+=100
            np.testing.assert_array_equal(orders_for(target,fc,altered,opening)[:t+1],q[:t+1])
        r=simulate(q,demand,*opening)
        w=ledger(q,demand,opening)
        assert np.isclose(sum(a["holding_cost"]+a["shortage_cost"] for a in w[2:]),r.scored_cost)
        assert np.isclose(w[2]["arrivals"],q[0].sum())
        assert np.isclose(w[7]["arrivals"],q[5].sum())
        for a in w:
            assert np.isclose(a["opening"]+a["arrivals"]-a["demand"]+a["lost_units"],a["ending"])
        s=score_scenarios(target,demand[:,None,:],tuple(a[None,:] for a in opening),fc)
        assert np.isclose(s["cost"],r.scored_cost)

def test_forward_select_does_not_use_same_fold():
    specs=[(0,ONES),(0,(.85,)*6)]
    costs=np.tile([10.,8.],(8,1))
    costs[3]=[0.,100.]
    assert select(costs[:3],specs,0.)==1
    r=forward_select(costs,specs)
    row=r["forward"][0]
    assert row["ids"][0]==1 and row["fold_costs"][0]==100.
    assert r["static_forward_costs"][0]==0.
    assert not r["use_weekly"]

"""Bounded advanced policy pilot and causality checks."""
from types import SimpleNamespace
import numpy as np
from vn2_from_scratch.advanced_policy import AdvancedFoldPolicy, candidates, bellman_cost, q_table
from vn2_from_scratch import hierarchical_research as h
from vn2_from_scratch import policy_search as base
from vn2_from_scratch import opus_research as op
from vn2_from_scratch.batch_policy import scenario_arrays
from vn2_from_scratch.simulator import simulate


def test_reduced_bellman_one_period_matches_direct_cost():
    draws=np.array([[0.,2.],[1.,4.],[3.,5.]])
    got=bellman_cost(draws,1,cap=8)
    expected=np.stack([np.mean(.2*np.maximum(0,np.arange(9)[:,None]-draws[:,j])+np.maximum(0,draws[:,j]-np.arange(9)[:,None]),axis=1) for j in range(2)])
    np.testing.assert_allclose(got,expected,rtol=0,atol=1e-12)


def test_q_learning_is_bounded_and_deterministic():
    a=q_table(1,2)
    assert a.shape==(25,) and (a>=0).all() and (a<=24).all()
    q_table.cache_clear()
    np.testing.assert_array_equal(a,q_table(1,2))


def test_advanced_pilot_all_families_causal_and_reference_costs():
    rng=np.random.default_rng(42)
    n=24
    model=SimpleNamespace(n=n,c=rng.poisson(3,(n,165)).astype(float))
    arrays={k:rng.uniform(0,6,(6,n,3)) for k in h.POINT_KEYS}
    arrays["qs"]=rng.uniform(0,12,(6,n,3))
    policy=AdvancedFoldPolicy("hierarchy",arrays,model,63)
    ss=[(rng.poisson(3,(8,n)).astype(float),tuple(rng.uniform(0,5,n) for _ in range(3))) for _ in range(3)]
    demand,opening=scenario_arrays(ss)
    specs=candidates("hierarchy")
    assert len(specs)==len(set(specs))
    for family in ("ss","adaptive","mpc","dp","rl"):
        spec=next(s for s in specs if s[0]==family)
        score=policy.score(spec,demand,opening)
        runs=[]
        for d,o in ss:
            orders=policy.replay_orders(spec,d,o)
            altered=d.copy()
            altered[3:]+=100
            np.testing.assert_array_equal(orders[:4],policy.replay_orders(spec,altered,o)[:4])
            runs.append(simulate(orders,d,*o))
        np.testing.assert_allclose(score["cost"],np.mean([r.scored_cost for r in runs]),atol=1e-9,rtol=0)
        np.testing.assert_allclose(score["fill"],np.mean([r.fill_rate_scored for r in runs]),atol=1e-12,rtol=0)


def test_controls_and_advanced_candidate_counts():
    for lane in ("hierarchy","causal-opus"):
        specs=candidates(lane)
        assert len(specs)==len(set(specs))==(67 if lane=="hierarchy" else 68)
    assert ("o_anchor",*op.PUBLISHED_OPUS) in candidates("causal-opus")

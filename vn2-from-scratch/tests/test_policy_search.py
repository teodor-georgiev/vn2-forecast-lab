"""Fixed candidate budget, anchor equivalence and selection isolation."""
from types import SimpleNamespace
import numpy as np
import pytest
from vn2_from_scratch import policy_search as s
from vn2_from_scratch import hierarchical_research as h
from vn2_from_scratch import opus_research as op
from vn2_from_scratch import ensemble_sweep as old


@pytest.mark.parametrize("lane",["hierarchy","causal-opus"])
def test_full_grid_unique_and_deterministic(lane):
    a=s.candidates(lane)
    assert len(a)==len(set(a))==50000
    assert a==s.candidates(lane)
    assert len(s.candidates(lane,100))==100


def test_freeze_requires_all_cv_folds():
    specs=s.candidates("hierarchy",100)
    with pytest.raises(ValueError):
        s.freeze(np.ones((2,100)),np.ones((2,100)),specs,"hierarchy")
    cost=np.ones((len(old.TRAIN_ORIGINS),100))*100
    fill=np.ones_like(cost)*.8
    cost[:,7]=10
    fill[:,8]=.96
    ids,_,_,feasible=s.freeze(cost,fill,specs,"hierarchy")
    assert 7 in ids and 8 not in ids and feasible==1


def test_hierarchy_control_target_matches_existing():
    model=SimpleNamespace(c=np.ones((5,165)))
    arrays={k:np.full((6,5,3),i+1.) for i,k in enumerate(h.POINT_KEYS)}
    arrays["qs"]=np.full((6,5,3),2.)
    policy=s.FoldPolicy("hierarchy",arrays,model,63)
    for spec in h.SPECS:
        target,fc=policy.target(("h_anchor",*spec))
        assert fc is None
        np.testing.assert_array_equal(target,h.target(policy.points,policy.qs,spec))


def test_opus_published_target_and_replay_match_existing():
    rng=np.random.default_rng(42)
    model=SimpleNamespace(c=np.ones((5,165)))
    arrays={"incumbent":rng.uniform(1,4,(6,5,3)),
            "actual":rng.uniform(1,4,(24,5,3)),
            "bin_multiplier":np.full(5,1.18)}
    arrays.update({"outer_"+k:rng.uniform(1,4,(6,5,3)) for k in op.COMPONENT_KEYS})
    arrays.update({"inner_"+k:rng.uniform(1,4,(24,5,3)) for k in op.COMPONENT_KEYS})
    policy=s.FoldPolicy("causal-opus",arrays,model,63)
    spec=op.PUBLISHED_OPUS
    family,share,seasonal,alpha,mult,horizon=spec
    fc=op.blend(policy.outer,family,share,seasonal)
    sigma=op.residual_sigma(arrays["actual"],op.blend(policy.inner,family,share,seasonal))
    prepared={spec:(fc,sigma[:,horizon-1],arrays["bin_multiplier"])}
    demand=rng.poisson(3,(8,5)).astype(float)
    opening=[np.ones(5)*2 for _ in range(3)]
    np.testing.assert_array_equal(policy.replay_orders(("o_anchor",*spec),demand,opening),
                                  op.orders_for(demand,opening,prepared,spec))


def test_missing_cache_cannot_fit():
    with pytest.raises(AssertionError):
        s.forbidden_fit()

def test_freeze_prefers_mean_cost_not_variability_penalty():
    specs=s.candidates("hierarchy",100)
    cost=np.full((len(old.TRAIN_ORIGINS),100),100.)
    fill=np.full_like(cost,.8)
    cost[:,7]=10
    cost[:,8]=0
    cost[-1,8]=60
    fill[:,9]=.99
    ids,robust,_,feasible=s.freeze(cost,fill,specs,"hierarchy")
    assert robust[7]<robust[8]
    assert 8 in ids and 7 not in ids and 9 not in ids
    assert feasible==1

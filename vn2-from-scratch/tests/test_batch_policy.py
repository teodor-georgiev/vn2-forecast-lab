"""Regression tests for the vectorized simulator against the scalar reference."""
import numpy as np
import pytest
from statistics import NormalDist
from vn2_from_scratch import ensemble_sweep as old
from vn2_from_scratch import opus_research as op
from vn2_from_scratch.batch_policy import scenario_arrays, score_scenarios
from vn2_from_scratch.simulator import simulate


def inputs():
    rng=np.random.default_rng(42)
    n=599
    scenarios=[(rng.poisson(3,size=(8,n)).astype(float)*(1+.1*(i%3)),
                tuple(rng.uniform(0,8,n) for k in range(3))) for i in range(9)]
    scenarios.append((np.zeros((8,n)),tuple(np.zeros(n) for _ in range(3))))
    return rng, scenarios


def average(results):
    return {"cost":float(np.mean([r.scored_cost for r in results])),
            "fill":float(np.mean([r.fill_rate_scored for r in results]))}


def test_order_up_to_parity():
    rng,ss=inputs()
    d,o=scenario_arrays(ss)
    for mult in (.5,1.1,1.3,2.0):
        target=rng.uniform(0,20,(6,599))*mult
        expected=average([old.rollout(target,y,state)[0] for y,state in ss])
        assert score_scenarios(target,d,o)==expected


def test_projected_policy_parity():
    rng,ss=inputs()
    d,o=scenario_arrays(ss)
    for spec in (op.PUBLISHED_OPUS,op.README_OPUS,op.SPECS[-1]):
        fc=rng.uniform(0,10,(6,599,3))
        sigma=rng.uniform(.5,3,599)
        mult=rng.uniform(1,1.2,599) if spec==op.PUBLISHED_OPUS else spec[4]
        prepared={spec:(fc,sigma,mult)}
        z=NormalDist().inv_cdf(spec[3])
        target=np.maximum(0,mult*(fc[:,:,2]+z*np.maximum(sigma,0)))
        expected=average([simulate(op.orders_for(y,state,prepared,spec),y,*state) for y,state in ss])
        assert score_scenarios(target,d,o,fc)==expected


def test_invalid_inputs_fail_closed():
    rng,ss=inputs()
    d,o=scenario_arrays(ss)
    with pytest.raises(ValueError):
        score_scenarios(np.full((6,599),np.nan),d,o)
    with pytest.raises(ValueError):
        scenario_arrays([(np.full((8,599),-1.),ss[0][1])])

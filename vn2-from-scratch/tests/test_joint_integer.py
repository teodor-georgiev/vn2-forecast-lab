import numpy as np
from vn2_from_scratch.multistage_risk import (
    joint_plan, vector_cost, decide_joint, rollout, extend_draws, MATCHED, JOINT_SPECS
)
from vn2_from_scratch.simulator import simulate
from vn2_from_scratch.verify import independent_simulate

def test_joint_integer_improves_warm_start_and_is_deterministic():
    rng=np.random.default_rng(20261201)
    draw=rng.poisson(4,(32,5,8)).astype(float)
    initial=rng.integers(0,8,(3,32,5)).astype(float)
    anchor=np.full((3,5),4.)
    for depth in (1,2,3,6):
        for mix in (.5,1.):
            for penalty in (1.,1.5):
                q,warm,best=joint_plan(initial,draw,anchor,depth,1.,mix,penalty)
                assert q.shape==(depth,3,5)
                assert np.all(q>=0) and np.all(q==np.rint(q))
                assert np.all(best<=warm+1e-9)
                np.testing.assert_allclose(best,vector_cost(initial,draw,q,1.,penalty))
                np.testing.assert_array_equal(q,joint_plan(initial,draw,anchor,depth,1.,mix,penalty)[0])

def test_vector_cost_matches_scalar_paths():
    draw=np.array([[[0,0,3,7,2]],[[0,0,8,1,5]]],float)
    initial=np.array([[[2],[0]]],float)
    q=np.array([[[4]],[[2]],[[3]]],float)
    values=[]
    for i in range(2):
        stock=initial[0,i,0];cost=0.
        for k in range(3):
            net=stock+q[k,0,0]-draw[i,0,2+k]
            cost+=(.5**k)*(.2*max(net,0)+1.5*max(-net,0))
            stock=max(net,0)
        values.append(cost)
    np.testing.assert_allclose(vector_cost(initial,draw,q,.5,1.5),[[np.mean(values)]])

def test_joint_rollout_causality_and_simulator_parity():
    rng=np.random.default_rng(12)
    demand=rng.integers(0,9,(8,2,4)).astype(float)
    opening=tuple(rng.integers(0,6,(2,4)).astype(float) for _ in range(3))
    fc=np.full((6,4,3),3.)
    draw=extend_draws(fc,rng.integers(-2,3,(32,4,3)),1.)
    target=np.full((6,4),5.)
    q,risk,event=rollout(demand,opening,fc,target,draw,3,1.,.5,joint_penalty=1.5)
    assert q.shape==risk.shape==event.shape==(6,2,4)
    assert np.all((risk>=0)&(risk<=1))
    for k in range(6):
        altered=demand.copy();altered[k:]+=20
        z,_,_=rollout(altered,opening,fc,target,draw,3,1.,.5,joint_penalty=1.5)
        np.testing.assert_array_equal(q[:k+1],z[:k+1])
    for i in range(2):
        a=[x[i] for x in opening]
        actual=simulate(q[:,i],demand[:,i],*a)
        independent=independent_simulate(q[:,i],demand[:,i],*a)
        np.testing.assert_allclose(actual.scored_cost,independent[3])
    assert len(MATCHED)==4 and len(JOINT_SPECS)==12

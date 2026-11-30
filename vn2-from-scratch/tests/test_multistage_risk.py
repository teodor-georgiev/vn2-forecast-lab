import numpy as np
from vn2_from_scratch.multistage_risk import decide,plan_cost,quantile,fit_calibration,counts,metrics,extend_draws,rollout,BINS,SPECS

def test_one_stage_order_and_cost():
    draw=np.zeros((32,2,5))
    draw[:,:,2]=np.arange(32)[:,None]%8
    zero=np.zeros((1,2))
    q,r=decide(draw,zero,zero,zero,zero,1,1.,1.)
    np.testing.assert_array_equal(q,quantile(draw[None,:,:,2]))
    np.testing.assert_allclose(r,(draw[None,:,:,2]>q[:,None]).mean(axis=1))
    initial=np.zeros((1,32,2))
    chosen=plan_cost(initial,draw,q,1,1.)
    for k in range(10):
        assert np.all(chosen<=plan_cost(initial,draw,np.full_like(q,k),1,1.)+1e-10)

def test_calibration_prior_only():
    risk=np.full((2,2),.125)
    event=np.array([[1,0],[1,1]])
    c=counts(risk,event)
    raw=np.linspace(0,1,BINS)
    np.testing.assert_array_equal(fit_calibration([]),raw)
    cal=fit_calibration([c*100])
    assert np.all(np.diff(cal)>=0)
    assert metrics(c,cal)["brier"]<metrics(c,raw)["brier"]

def test_shared_future_plan_and_causal_rollout():
    fc=np.ones((6,2,3))*2
    residual=np.zeros((32,2,3))
    draws=extend_draws(fc,residual,1.)
    assert draws.shape==(6,32,2,5)
    d=np.ones((8,1,2))*2
    opening=tuple(np.ones((1,2)) for _ in range(3))
    t=np.ones((6,2))*3
    q,r,e=rollout(d,opening,fc,t,draws,3,1.,.5)
    assert q.shape==r.shape==e.shape==(6,1,2)
    for k in range(6):
        altered=d.copy();altered[k:]+=20
        z,_,_=rollout(altered,opening,fc,t,draws,3,1.,.5)
        np.testing.assert_array_equal(q[:k+1],z[:k+1])
    assert len(SPECS)==32

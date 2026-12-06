import numpy as np
from vn2_from_scratch.stockout_risk import decide,residual_paths,rollout,forecast_components,sample_paths,SPECS

def test_empirical_order_minimizes_single_week_cost():
    draw=np.array([[[1,2,0]],[[1,2,2]],[[2,1,4]],[[2,2,6]],[[2,2,8]],[[3,3,10]]],float)
    oh=np.array([[2.]])
    a0=np.array([[1.]])
    a1=np.array([[2.]])
    q,risk=decide(draw,oh,a0,a1,5/6,np.zeros_like(oh),1.)
    end=np.maximum(0,np.maximum(0,oh+a0-draw[:,:,0])+a1-draw[:,:,1])
    costs=[np.mean(.2*np.maximum(0,end+k-draw[:,:,2])+np.maximum(0,draw[:,:,2]-end-k)) for k in range(16)]
    assert np.isclose(costs[int(q.item())],min(costs))
    assert np.isclose(risk.item(),np.mean(draw[:,:,2]>end+q))

def test_residual_paths_do_not_treat_missing_as_zero():
    actual=np.ones((24,3,3))*4
    actual[:,1]=np.nan
    pred=np.ones_like(actual)*2
    paths=residual_paths(actual,pred)
    assert paths.shape==(128,3,3)
    assert np.isfinite(paths).all()
    assert np.all(paths[:,0]==2)
    assert np.all(paths[:,1]>0)

def test_causal_rollout():
    fc=np.ones((6,2,3))*2
    draws=np.stack([sample_paths(x,np.zeros((32,2,3)),1.) for x in fc])
    d=np.ones((8,1,2))*2
    opening=tuple(np.ones((1,2)) for _ in range(3))
    q,risk,event=rollout(d,opening,fc,np.ones((6,2))*3,draws)
    assert risk.shape==event.shape==(6,1,2)
    for t in range(6):
        altered=d.copy();altered[t:]+=10
        z,_,_=rollout(altered,opening,fc,np.ones((6,2))*3,draws)
        np.testing.assert_array_equal(q[:t+1],z[:t+1])

def test_component_weights_and_bias():
    arrays={"actual":np.full((24,2,3),4.)}
    for prefix,n in (("inner_",24),("outer_",6)):
        for k,v in (("seasonal",4.),("lgb_mean",1.),("cb_mean",2.)):
            arrays[prefix+k]=np.full((n,2,3),v)
    anchor=("project","diverse",.3,.4,.55,1.22,2,.875,1.05)
    a,_=forecast_components(arrays,anchor,"original")
    b,_=forecast_components(arrays,anchor,"weights")
    c,_=forecast_components(arrays,anchor,"bias")
    assert np.all(b>a)
    assert np.all(c>a)
    assert len(SPECS)==72


def test_sku_specific_critical_fractiles_choose_different_orders():
    draw=np.zeros((4,2,3))
    draw[:,0,2]=[0,1,2,3]
    draw[:,1,2]=[0,2,4,6]
    zero=np.zeros((1,2))
    q,risk=decide(draw,zero,zero,zero,np.array([.5,.75]),zero,1.)
    np.testing.assert_array_equal(q,np.array([[1.,4.]]))
    assert risk.shape==(1,2)


def test_segment_alpha_candidate_bank_is_deterministic():
    from vn2_from_scratch.stockout_risk import segment_specs
    a=segment_specs(8);b=segment_specs(8)
    assert a==b and len(a)==24 and len({x[1] for x in a})==24
    assert all(len(x[1])==8 and all(v in (.75,.8,5/6,.9) for v in x[1]) for x in a)

import numpy as np
from vn2_from_scratch.censored_hurdle import reconstruct, estimate, features, pseudo_censor

def test_stockout_reconstruction_preserves_observed_zeros_and_lower_bounds():
    sales=np.array([[0,4,0,2,7],[1,3,2,0,1]],float)
    available=np.array([[1,1,0,1,0],[1,1,1,0,1]],bool)
    groups=np.array([0,0])
    masked,rolling,tail=reconstruct(sales,available,groups)
    assert np.isnan(masked[0,2])
    assert masked[0,0]==0
    for p in (rolling,tail):
        np.testing.assert_array_equal(p[available],sales[available])
        assert np.all(p[~available]>=sales[~available])
        assert np.isfinite(p).all()
    assert tail[0,2]>0

def test_reconstruction_and_features_are_causal():
    rng=np.random.default_rng(42)
    sales=rng.poisson(3,(4,42)).astype(float)
    available=rng.random(sales.shape)>.2
    groups=np.array([0,0,1,1])
    woy=np.arange(42)+1
    original=reconstruct(sales,available,groups)
    altered=sales.copy();altered[:,33:]+=100
    av2=available.copy();av2[:,33:]=~av2[:,33:]
    changed=reconstruct(altered,av2,groups)
    for a,b in zip(original,changed):
        np.testing.assert_array_equal(a[:,:33],b[:,:33])
        x=features(a,available,woy,[groups])
        y=features(b,av2,woy,[groups])
        for k in (1,2,3):
            np.testing.assert_array_equal(x[33,k],y[33,k])
    assert features(original[2],available,woy,[groups])[33,3].shape==(4,31)

def test_empty_history_and_pseudo_censor():
    groups=np.zeros(4,dtype=int)
    a,b=estimate(np.empty((4,0)),np.arange(4),groups)
    np.testing.assert_array_equal(a,np.arange(4))
    np.testing.assert_array_equal(b,np.arange(4))
    sales=np.ones((4,42))*3
    avail=np.ones_like(sales,dtype=bool)
    masked,_,_=reconstruct(sales,avail,groups)
    rows=pseudo_censor(sales,avail,masked,groups,26)
    assert rows["rolling"][2]>0
    assert rows["rolling"][0]==0
    assert rows["empirical_tail"][0]==0
    assert rows["observed_lower_bound"][0]>0

import numpy as np
from vn2_from_scratch.availability_target import flags,adjust,choose,BASE,SPECS

def test_masked_target_and_slow_adjustment():
    t=np.ones((6,3))*10
    a=np.tile([1.,.5,0.],(6,1))
    s=np.tile([False,True,False],(6,1))
    np.testing.assert_array_equal(adjust(t,a,s,BASE),t)
    np.testing.assert_allclose(adjust(t,a,s,(.8,.5,1.2)),np.tile([8.,7.2,4.],(6,1)))

def test_flag_calibration_is_causal():
    rng=np.random.default_rng(42)
    c=rng.poisson(2,(3,70)).astype(float)
    c[0,12:20]=np.nan
    altered=c.copy();altered[:,40:]=np.nan
    a,b=flags(c,40);x,y=flags(altered,40)
    np.testing.assert_array_equal(a[0],x[0])
    np.testing.assert_array_equal(b[0],y[0])
    assert a.shape==(6,3)

def test_selection_only_uses_given_folds():
    scores=np.ones((8,len(SPECS)))
    scores[:3,0]=0
    scores[3:,1]=0
    assert choose(scores[:3])==0
    assert choose(scores)==1
    assert len(SPECS)==165

def test_fast_anchors_are_frozen_opus_only():
    from vn2_from_scratch.availability_target import FROZEN_ANCHORS,FROZEN_FORWARD
    assert len(FROZEN_ANCHORS)==3 and all(a[0]=="causal-opus" for a in FROZEN_ANCHORS)
    assert FROZEN_FORWARD==(1,1,2,0,0)
    assert len(set(FROZEN_FORWARD))==3

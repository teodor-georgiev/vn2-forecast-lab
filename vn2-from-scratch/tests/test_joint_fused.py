import numpy as np
import pytest
pytest.importorskip("numba")
from vn2_from_scratch.joint_fused import fused_joint
from vn2_from_scratch.multistage_risk import joint_plan, rollout, extend_draws

def test_fused_exact_orders_and_costs():
    rng=np.random.default_rng(20261201)
    for n in (1,3,9):
        for d in (1,2,3):
            for mix in (.5,1.):
                for p in (1.,1.5):
                    draw=rng.poisson(4,(32,599,5)).astype(float)
                    initial=rng.integers(0,8,(n,32,599)).astype(float)
                    anchor=rng.integers(0,10,(n,599)).astype(float)
                    args=(initial,draw,anchor,d,1.,mix,p)
                    a=joint_plan(*args)
                    b=fused_joint(*args)
                    np.testing.assert_array_equal(a[0],b[0])
                    np.testing.assert_allclose(a[1:],b[1:],rtol=0,atol=1e-10)

def test_fused_rolling_policy_parity():
    rng=np.random.default_rng(20261202)
    demand=rng.integers(0,12,(8,3,10)).astype(float)
    opening=tuple(rng.integers(0,8,(3,10)).astype(float) for _ in range(3))
    fc=np.full((6,10,3),4.)
    draw=extend_draws(fc,rng.integers(-3,4,(32,10,3)),.6)
    target=np.full((6,10),7.)
    args=(demand,opening,fc,target,draw,3,1.,.5)
    a=rollout(*args,joint_penalty=1.5)
    b=rollout(*args,joint_penalty=1.5,joint_backend="numba")
    for x,y in zip(a,b):
        np.testing.assert_array_equal(x,y)

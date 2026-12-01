import numpy as np
import pytest
pytest.importorskip("numba")
from vn2_from_scratch.genetic_policy import (
    SEEDS, DEV, CHECK, encode, nodes, depth, child, random_tree, evaluate, evolve
)
from vn2_from_scratch.verify import independent_simulate
from vn2_from_scratch.simulator import simulate

def fixture():
    rng=np.random.default_rng(42)
    f=rng.integers(0,12,(6,11,6)).astype(float)
    d=rng.integers(0,12,(8,3,11)).astype(float)
    d[:,0,:]=0
    o=rng.integers(0,8,(3,3,11)).astype(float)
    return f,d,o

def test_gp_grammar_and_evolution_deterministic():
    rng=np.random.default_rng(21)
    a=random_tree(rng)
    for _ in range(500):
        a=child(rng,a,random_tree(rng))
        assert nodes(a)<=31 and depth(a)<=4 and len(encode(a))==nodes(a)
    with pytest.raises(ValueError):encode("arbitrary Python")
    f=fixture()
    a=evolve([f],population=12,generations=2)
    assert a==evolve([f],population=12,generations=2)
    assert a[3]>=12
    assert DEV== (63,72,81,90) and CHECK==(99,108,117,126)

def test_gp_causal_and_simulator_parity():
    f,d,o=fixture()
    trees=SEEDS+(("gate",("sub","remaining","0.5"),("mul","2","need95")),)
    metrics,q=evaluate(trees,(f,d,o),trace=True)
    assert np.all(q>=0) and np.all(q==np.rint(q))
    for k in range(6):
        altered=d.copy();altered[k:]+=30
        _,z=evaluate(trees,(f,altered,o),trace=True)
        np.testing.assert_array_equal(z[:,:k+1],q[:,:k+1])
    for j in range(len(trees)):
        refs=[simulate(q[j,:,i],d[:,i],*o[:,i]) for i in range(d.shape[1])]
        for i,r in enumerate(refs):
            assert abs(r.scored_cost-independent_simulate(q[j,:,i],d[:,i],*o[:,i])[3])<1e-8
        np.testing.assert_allclose(metrics[j],[np.mean([r.scored_cost for r in refs]),
                                               np.mean([r.fill_rate_scored for r in refs])],atol=1e-10)

def test_anchor_terminal_matches_manual_policy():
    f,d,o=fixture()
    _,q=evaluate(["anchor"],(f,d,o),trace=True)
    oh,a0,a1=o.copy()
    for t in range(6):
        projected=np.maximum(0,np.maximum(0,oh+a0-f[t,:,0])+a1-f[t,:,1])
        expected=np.maximum(0,np.rint(f[t,:,3]-projected))
        np.testing.assert_array_equal(q[0,t],expected)
        oh=np.maximum(0,oh+a0-d[t])
        a0,a1=a1,expected

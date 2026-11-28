"""Cache contracts: zero fits on a warm run, exact output and causal identity."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from vn2_from_scratch.forecast_cache import ForecastCache, fold_split
from vn2_from_scratch.hierarchical_research import cached_prepare, POINT_KEYS, target, BASELINE
from vn2_from_scratch.opus_research import prepare, COMPONENT_KEYS


def fixture(tmp_path, kind="hierarchy", required=False, producer="test-v1"):
    model=SimpleNamespace(n=3,c=np.ones((3,165)),woy=np.arange(165)%52+1)
    ds=SimpleNamespace(keys=np.array([[1,1],[1,2],[2,1]]),
                       master=pd.DataFrame({"Store":[1,1,2],"Product":[1,2,1]}))
    cache=ForecastCache(tmp_path,kind,producer,model,ds,required=required)
    return model,ds,cache


def test_cache_exact_roundtrip_and_no_build(tmp_path):
    m,ds,cache=fixture(tmp_path)
    source=np.array([[1.,np.nan],[3.,4.]])
    schema={"x":((2,2),True)}
    a=cache.get(63,schema,lambda:{"x":source})
    _,_,warm=fixture(tmp_path,required=True)
    b=warm.get(63,schema,lambda:pytest.fail("unexpected training"))
    np.testing.assert_array_equal(a["x"],b["x"])
    assert warm.summary()["hits"]==1 and warm.summary()["misses"]==0


def test_identity_causal_and_producer_specific(tmp_path):
    m,ds,cache=fixture(tmp_path)
    key=cache.identity(63)
    m.c[:,68:]=99
    assert cache.identity(63)==key
    m.c[:,67]=99
    assert cache.identity(63)!=key
    _,_,other=fixture(tmp_path,producer="different")
    assert other.identity(63)!=key
    assert [fold_split(t) for t in (63,135,157)]==["cv","holdout","replay"]


def test_required_missing_or_corrupt_fails_closed(tmp_path):
    _,_,warm=fixture(tmp_path,required=True)
    schema={"x":((2,),False)}
    with pytest.raises(FileNotFoundError):
        warm.get(63,schema,lambda:pytest.fail("unexpected training"))
    _,_,cold=fixture(tmp_path)
    cold.get(63,schema,lambda:{"x":np.ones(2)})
    path=next(tmp_path.rglob("*.npz"))
    with np.load(path,allow_pickle=False) as z:
        meta=z["metadata"]
    np.savez_compressed(path,metadata=meta,x=np.zeros(2))
    with pytest.raises(ValueError,match="checksum"):
        warm.get(63,schema,lambda:pytest.fail("unexpected training"))


def test_hierarchy_cold_warm_policy_equivalence(tmp_path):
    m,ds,cold=fixture(tmp_path)
    shape=(6,3,3)
    m.prepare_all=lambda *args:({k:np.full(shape,1.+i) for i,k in enumerate(POINT_KEYS)},np.ones(shape),[1.]*6)
    p,q,f=cached_prepare(m,ds,63,None,0,11,cold)
    m.prepare_all=lambda *args:pytest.fail("unexpected training")
    _,_,warm=fixture(tmp_path,required=True)
    pp,qq,ff=cached_prepare(m,ds,63,None,0,11,warm)
    np.testing.assert_array_equal(target(p,q,BASELINE),target(pp,qq,BASELINE))
    assert f==ff


def test_opus_component_cache_reuses_forecasts_across_policy_grid(tmp_path,monkeypatch):
    from vn2_from_scratch import opus_research as op
    m,ds,cold=fixture(tmp_path,"opus")
    arrays={"incumbent":np.ones((6,3,3)),"actual":np.ones((24,3,3)),
            "bin_multiplier":np.ones(3)}
    arrays.update({"outer_"+k:np.ones((6,3,3)) for k in COMPONENT_KEYS})
    arrays.update({"inner_"+k:np.ones((24,3,3)) for k in COMPONENT_KEYS})
    monkeypatch.setattr(op,"prepare_components",lambda *args:arrays)
    first=prepare(m,63,None,0,11,cold)
    _,_,warm=fixture(tmp_path,"opus",required=True)
    monkeypatch.setattr(op,"prepare_components",lambda *args:pytest.fail("unexpected training"))
    extra=("diverse",.7,.3,.8,1.05,3)
    monkeypatch.setattr(op,"SPECS",op.SPECS+[extra])
    second=prepare(m,63,None,0,11,warm)
    assert extra in second
    for spec in first:
        for a,b in zip(first[spec],second[spec]):
            np.testing.assert_array_equal(a,b)

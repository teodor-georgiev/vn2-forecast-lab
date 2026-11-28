"""Verify cached feature and batched prediction equivalence."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from vn2_from_scratch.ensemble_sweep import Forecasts, mean
from vn2_from_scratch.hierarchical_research import Hierarchy
from vn2_from_scratch.opus_research import component_forecasts


def panel():
    rng=np.random.default_rng(42)
    c=rng.poisson(3,size=(24,165)).astype(float)
    c[rng.random(c.shape)<.2]=np.nan
    c[0,:]=np.nan
    return c,np.arange(165)%52+1


def reference_feature(model,t,h):
    x=[]
    for w in (4,8,13,26,52):
        b=model.c[:,max(0,t-w):t]
        x.extend([mean(b),np.nan_to_num(np.nanstd(b,axis=1)),np.isfinite(b).mean(axis=1),mean(np.where(np.isfinite(b),b==0,np.nan))])
    for lag in (1,2,3,4,13,26,52):
        x.append(np.nan_to_num(model.c[:,t-lag],nan=-1.) if t>=lag else np.full(model.n,-1.))
    x.extend([model.seasonal(t)[:,h-1],np.full(model.n,h),
              np.full(model.n,np.sin(2*np.pi*model.woy[t+h-1]/52)),
              np.full(model.n,np.cos(2*np.pi*model.woy[t+h-1]/52))])
    return np.column_stack(x).astype(np.float32)


def test_feature_cache_is_exact_and_causal():
    c,woy=panel()
    m=Forecasts(c,woy)
    for t in (26,52,81,157,162):
        for h in (3,1,2):
            np.testing.assert_array_equal(m.feature(t,h),reference_feature(m,t,h))
        changed=c.copy(); changed[:,t:]=100
        for h in (1,2,3):
            np.testing.assert_array_equal(m.feature(t,h),Forecasts(changed,woy).feature(t,h))
    assert len(m.feature_bases)==5


def test_batched_point_predictions_match_original_for_real_models():
    c,woy=panel()
    keys=np.column_stack([np.arange(len(c))%4,np.arange(len(c))])
    master=pd.DataFrame(keys,columns=["Store","Product"])
    for k in ("ProductGroup","Division","Department","DepartmentGroup","StoreFormat","Format"):
        master[k]=np.arange(len(c))%3
    f=Hierarchy(c,woy,SimpleNamespace(master=master,keys=keys))
    train=f.point_batch(range(35,40))
    y=np.arange(len(train))%7
    cb=CatBoostRegressor(iterations=5,depth=3,thread_count=2,verbose=False,allow_writing_files=False,cat_features=f.cat_names,random_seed=42)
    cb.fit(train,y)
    lgb=LGBMRegressor(n_estimators=5,n_jobs=2,verbosity=-1,random_state=42)
    lgb.fit(train,y,categorical_feature=f.cat_names)
    origins=range(42,46)
    models={"cb_default":cb,"cb_deep":cb,"lgb_default":lgb,"lgb_shallow":lgb}
    batched=component_forecasts(f,models,origins)
    expected_cb=np.stack([f.predict_point(cb,t) for t in origins])
    expected_lgb=np.stack([f.predict_point(lgb,t) for t in origins])
    for key in ("cb_default","cb_mean"):
        np.testing.assert_array_equal(batched[key],expected_cb)
    for key in ("lgb_default","lgb_mean"):
        np.testing.assert_array_equal(batched[key],expected_lgb)
    np.testing.assert_array_equal(batched["seasonal"],np.stack([f.seasonal(t) for t in origins]))

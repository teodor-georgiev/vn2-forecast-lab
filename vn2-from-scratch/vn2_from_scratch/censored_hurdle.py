"""Matched causal stockout reconstruction pilot; no use of imputed evaluation labels."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
from lightgbm import LGBMRegressor, LGBMClassifier
from . import ensemble_sweep as old
from . import hierarchical_research as h
from . import policy_search as base
from . import opus_research as op
from .batch_policy import scenario_arrays, score_scenarios
from .weekly_inventory import orders_for
from .simulator import simulate
from .verify import independent_simulate

MODES=("masked_poisson","rolling_features","tail_features","tail_weighted","hurdle_masked","hurdle_tail")
SPEC=("o_anchor",*op.PUBLISHED_OPUS)

def means(x):
    n=np.isfinite(x).sum(axis=1)
    return np.divide(np.nansum(x,axis=1),n,out=np.zeros(len(x)),where=n>0),n

def estimate(history,lower,groups):
    """Only earlier fully observed weeks; lower is observed sales, not a known capacity."""
    history=np.asarray(history,float); lower=np.asarray(lower,float)
    if history.ndim!=2 or lower.shape!=(len(history),) or np.any(lower<0):
        raise ValueError("invalid observed history/lower bound")
    mu,n=means(history[:,-26:])
    # Pooled prior provides a fallback for sparse SKU histories.
    prior=h.pool_mean(np.where(n>0,mu,np.nan),groups)
    mu=(n*mu+5*prior)/(n+5)
    rolling=np.maximum(lower,mu)
    valid=np.isfinite(history)&(history>=lower[:,None])
    cnt=valid.sum(axis=1)
    total=np.where(valid,history,0.).sum(axis=1)
    tail=np.maximum(lower,(total+5*rolling)/(cnt+5))
    return rolling,tail

def reconstruct(sales,available,groups):
    sales=np.asarray(sales,float); available=np.asarray(available,bool)
    if sales.shape!=available.shape or sales.ndim!=2 or np.any(sales<0) or not np.isfinite(sales).all():
        raise ValueError("invalid sales panel")
    masked=np.where(available,sales,np.nan)
    rolling=masked.copy(); tail=masked.copy()
    for t in range(sales.shape[1]):
        a,b=estimate(masked[:,max(0,t-52):t],sales[:,t],groups)
        rolling[:,t]=np.where(available[:,t],sales[:,t],a)
        tail[:,t]=np.where(available[:,t],sales[:,t],b)
    return masked,rolling,tail

def features(panel,available,woy,ids):
    n,T=panel.shape
    result={}
    for t in range(26,T-2):
        x=[]
        for w in (4,8,13,26,52):
            v=panel[:,max(0,t-w):t]
            m,_=means(v)
            sd,_=means((v-m[:,None])**2)
            z,_=means(np.where(np.isfinite(v),v==0,np.nan))
            x.extend([m,np.sqrt(sd),z,available[:,max(0,t-w):t].mean(axis=1)])
        for lag in (1,2,3,4,13,26,52):
            x.append(panel[:,t-lag] if t>=lag else np.full(n,np.nan))
        x.extend(ids)
        common=np.column_stack(x)
        for k in (1,2,3):
            angle=2*np.pi*woy[t+k-1]/52.
            result[t,k]=np.column_stack([common,np.full(n,k),np.full(n,np.sin(angle)),np.full(n,np.cos(angle))]).astype(np.float32)
    return result

def fit_predict(mode,xx,masked,tail,origin,cat):
    X=[];Y=[];W=[]
    for t in range(26,origin):
        for k in (1,2,3):
            j=t+k-1
            if j>=origin: continue
            observed=np.isfinite(masked[:,j])
            target=tail[:,j] if mode=="tail_weighted" else masked[:,j]
            use=np.isfinite(target)
            X.append(xx[t,k][use]);Y.append(target[use])
            W.append(np.where(observed[use],1.,.25))
    X=np.concatenate(X);Y=np.concatenate(Y);W=np.concatenate(W)
    pred=np.concatenate([xx[t,k] for t in range(origin,origin+6) for k in (1,2,3)])
    params=dict(n_estimators=80,learning_rate=.06,num_leaves=23,min_child_samples=80,
                reg_lambda=5,n_jobs=2,verbosity=-1,random_state=42,deterministic=True,force_col_wise=True)
    if mode.startswith("hurdle"):
        pos=Y>0
        if not pos.any(): p=np.zeros(len(pred))
        else:
            if pos.all(): prob=np.ones(len(pred))
            else:
                clf=LGBMClassifier(**params)
                clf.fit(X,pos,categorical_feature=cat)
                prob=clf.predict_proba(pred)[:,1]
            reg=LGBMRegressor(objective="poisson",**params)
            reg.fit(X[pos],Y[pos],categorical_feature=cat)
            p=prob*np.maximum(1.,reg.predict(pred))
    else:
        reg=LGBMRegressor(objective="poisson",**params)
        reg.fit(X,Y,sample_weight=W,categorical_feature=cat)
        p=reg.predict(pred)
    return np.maximum(0,p).reshape(6,3,len(masked)).transpose(0,2,1)

def pseudo_censor(sales,available,masked,groups,origin):
    """Hide known outcomes with simulated caps; no naturally censored truth claimed."""
    totals={k:[0.,0.,0] for k in ("observed_lower_bound","rolling","empirical_tail")}
    for t in range(origin,origin+8):
        past=masked[:,max(0,t-52):t]
        mu,_=means(past)
        rng=np.random.default_rng(20261022+t)
        cap=np.where(rng.random(len(mu))<.5,0,np.maximum(1,np.floor(.5*mu)))
        actual=sales[:,t]
        take=available[:,t]&(rng.random(len(mu))<.35)&(actual>=cap)
        lower=np.minimum(actual,cap)
        a,b=estimate(past,lower,groups)
        for name,value in (("observed_lower_bound",lower),("rolling",a),("empirical_tail",b)):
            totals[name][0]+=float(np.abs(value[take]-actual[take]).sum())
            totals[name][1]+=float((value[take]-actual[take]).sum())
            totals[name][2]+=int(take.sum())
    return totals

def metric(fc,masked,origin):
    actual=np.stack([masked[:,t:t+3] for t in range(origin,origin+6)])
    valid=np.isfinite(actual)
    return [float(np.abs(fc[valid]-actual[valid]).sum()),float(actual[valid].sum()),float((fc[valid]-actual[valid]).sum()),int(valid.sum())]

def run(cache_root,out):
    started=time.monotonic()
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    ds=old.load_dataset()
    _,r=old.run_organizer_benchmark(ds); assert abs(r.scored_cost-4334)<1e-6
    sales=np.hstack([ds.history,ds.game_sales])
    avail=ds.in_stock_full
    c,woy,_=old.full_panel(ds)
    model=h.Hierarchy(c,woy,ds)
    ids=list(model.ids.values())
    groups=model.ids["ProductGroup"]
    masked,rolling,tail=reconstruct(sales,avail,groups)
    np.testing.assert_array_equal(masked,c)
    assert np.all(tail[~avail]>=sales[~avail]) and np.all(rolling[~avail]>=sales[~avail])
    panels={"masked":masked,"rolling":rolling,"tail":tail}
    fs={k:features(v,avail,woy,ids) for k,v in panels.items()}
    cat=list(range(27,27+len(ids)))
    cache=base.cache_for("causal-opus",cache_root,model,ds)
    def forecasts(origin,modes):
        arrays=base.load_fold("causal-opus",cache,model,ds,origin)
        policy=base.FoldPolicy("causal-opus",arrays,model,origin)
        target,fc=policy.target(SPEC)
        result={"champion":(target,fc)}
        for mode in modes:
            key="rolling" if mode=="rolling_features" else "tail" if "tail" in mode else "masked"
            p=fit_predict(mode,fs[key],masked,tail,origin,cat)
            # Same champion safety stock, scale and projected stock rule for every model.
            tg=np.maximum(0,target+arrays["bin_multiplier"]*(p[:,:,2]-fc[:,:,2]))
            result[mode]=(tg,p)
        return result
    def score(origin,modes):
        demand,opening=scenario_arrays(list(h.scenarios(sales,c,origin)))
        demand=demand[:,::3]; opening=tuple(a[::3] for a in opening)
        row={}
        for name,(tg,fc) in forecasts(origin,modes).items():
            row[name]=score_scenarios(tg,demand,opening,fc)|{"forecast":metric(fc,masked,origin)}
        return row
    cv=[]; artificial=[]
    for o in old.TRAIN_ORIGINS:
        cv.append(score(o,MODES))
        artificial.append(pseudo_censor(sales,avail,masked,groups,o))
        print("VN2_CENSOR_PROGRESS",o,flush=True)
    names=("champion",*MODES)
    def aggregate(rows,name):
        a,b,bias,n=np.sum([r[name]["forecast"] for r in rows],axis=0)
        return {"nominal_cost":float(np.mean([r[name]["cost"] for r in rows])),
                "fill":float(np.mean([r[name]["fill"] for r in rows])),
                "wape":float(a/max(b,1e-9)),"bias":float(bias/max(b,1e-9)),
                "uncensored_forecast_rows":int(n),"fold_costs":[r[name]["cost"] for r in rows]}
    cv_summary={name:aggregate(cv,name) for name in names}
    # Select by nominal historical CV cost only. Freeze before scoring reserved windows.
    selected=min(names,key=lambda name:cv_summary[name]["nominal_cost"])
    frozen={"selected":selected,"cv":cv_summary,"objective":"nominal official cost on observed-sales proxy"}
    (out/"frozen.json").write_text(json.dumps(frozen,indent=2))
    controls=tuple(dict.fromkeys(("masked_poisson",selected)))
    hold=[score(o,tuple(m for m in controls if m!="champion")) for o in old.HOLDOUT]
    replay={}
    demand=ds.game_sales.T; opening=(ds.on_hand0,ds.pipe_w1,ds.pipe_w2)
    for name,(tg,fc) in forecasts(157,tuple(m for m in controls if m!="champion")).items():
        q=orders_for(tg,fc,demand,opening)
        for t in range(6):
            changed=demand.copy();changed[t:]+=100
            np.testing.assert_array_equal(orders_for(tg,fc,changed,opening)[:t+1],q[:t+1])
        r=simulate(q,demand,*opening)
        assert abs(independent_simulate(q,demand,*opening)[3]-r.scored_cost)<1e-6
        assert np.allclose(r.weekly_total[:2],[380.6,533.2])
        replay[name]={"cost":r.scored_cost,"fill":r.fill_rate_scored,"holding":r.scored_holding,"lost":r.lost_units_scored}
    assert abs(replay["champion"]["cost"]-3670)<1e-6
    pseudo={}
    for name in artificial[0]:
        ae,bias,n=np.sum([r[name] for r in artificial],axis=0)
        pseudo[name]={"mae":float(ae/n),"bias":float(bias/n),"rows":int(n)}
    stats=cache.summary();assert stats["hits"]==11 and stats["misses"]==0 and stats["required"]
    report=frozen|{"validity":"retrospective; historical windows previously exposed; naturally censored latent demand unobservable",
                   "history_rows":int(ds.history.size),"history_censored":int((~ds.in_stock).sum()),
                   "history_censored_positive_sales":int(((~ds.in_stock)&(ds.history>0)).sum()),
                   "history_censored_zero_sales":int(((~ds.in_stock)&(ds.history==0)).sum()),
                   "pseudo_censor":pseudo,"holdout":{name:aggregate(hold,name) for name in hold[0]},
                   "replay":replay,"cache":stats,"elapsed_seconds":time.monotonic()-started}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print("VN2_CENSOR_REPORT "+json.dumps(report),flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--forecast-cache",required=True)
    p.add_argument("--out-dir",required=True)
    a=p.parse_args()
    run(a.forecast_cache,a.out_dir)

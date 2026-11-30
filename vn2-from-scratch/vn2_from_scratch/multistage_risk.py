"""Rolling open-loop stochastic replenishment with prior-fold risk calibration.

All future planned orders are shared across demand paths. Only the first
order is executed. Beyond the three cached horizons, persistence of the
third-horizon forecast and rotated residual paths are explicit approximations.
"""
from __future__ import annotations
import argparse,itertools,json,time
from pathlib import Path
import numpy as np
from sklearn.isotonic import IsotonicRegression
from . import policy_search as base
from . import ensemble_sweep as old
from . import hierarchical_research as h
from . import stockout_risk as sr
from .availability_target import FROZEN_ANCHORS,FROZEN_FORWARD,flags,adjust
from .batch_policy import scenario_arrays
from .simulator import simulate
from .verify import independent_simulate
from .config import HOLDING_COST,SHORTAGE_COST

ALPHA=SHORTAGE_COST/(HOLDING_COST+SHORTAGE_COST)
SPECS=list(itertools.product(("original","weights"),(.6,1.),(2,3),(.5,1.),(.5,1.)))
CONTROLS=("fixed","global95","adaptive","single_weights","single_original")
BINS=sr.DRAWS+1

def quantile(need):
    k=int(np.ceil(ALPHA*need.shape[1]))-1
    return np.maximum(0,np.partition(need,k,axis=1)[:,k])

def plan_cost(initial,draw,q,depth,weight):
    """Common open-loop future orders; never optimize separately by realized path."""
    stock=initial+q[:,None]
    total=np.zeros_like(stock)
    for k in range(depth):
        need=draw[None,:,:,2+k]-stock
        total+=(weight**k)*(HOLDING_COST*np.maximum(-need,0)+SHORTAGE_COST*np.maximum(need,0))
        stock=np.maximum(0,-need)
        if k+1<depth:
            future=quantile(draw[None,:,:,3+k]-stock)
            stock=stock+future[:,None]
    return total.mean(axis=1)

def decide(draw,oh,a0,a1,anchor,depth,weight,mix):
    end1=np.maximum(0,oh[:,None]+a0[:,None]-draw[None,:,:,0])
    initial=np.maximum(0,end1+a1[:,None]-draw[None,:,:,1])
    need=draw[None,:,:,2]-initial
    single=quantile(need)
    # Include no order, anchor and exact one-stage order. Bounded integer search.
    candidates=[np.zeros_like(anchor),anchor,single]
    candidates += [np.maximum(0,np.rint(single*m)) for m in (.5,.75,1.25,1.5)]
    candidates += [np.maximum(0,single+d) for d in (-2,-1,1,2)]
    best=np.full_like(anchor,np.inf);chosen=np.zeros_like(anchor)
    for candidate in candidates:
        q=np.maximum(0,np.rint((1-mix)*anchor+mix*candidate))
        loss=plan_cost(initial,draw,q,depth,weight)
        use=loss<best
        chosen=np.where(use,q,chosen);best=np.minimum(best,loss)
    risk=(need>chosen[:,None]).mean(axis=1)
    return chosen,risk

def extend_draws(fc,residual,spread):
    # No t+1 forecast is available at t. Repeat the last known horizon and
    # deterministically rotate residual paths to approximate further horizons.
    out=[]
    for f in fc:
        d=sr.sample_paths(f,residual,spread)
        more=[np.maximum(0,np.rint(f[None,:,2]+spread*np.roll(residual[:,:,2],shift,axis=0))) for shift in (7,13)]
        out.append(np.concatenate([d,np.stack(more,axis=2)],axis=2))
    return np.stack(out)

def rollout(demand,opening,fc,target,draw,depth,weight,mix):
    oh,a0,a1=[np.array(x,float,copy=True) for x in opening]
    q=[];risks=[];events=[]
    for t in range(8):
        if t<6:
            projected=np.maximum(0,np.maximum(0,oh+a0-fc[t,:,0])+a1-fc[t,:,1])
            anchor=np.maximum(0,np.rint(target[t]-projected))
            order,risk=decide(draw[t],oh,a0,a1,anchor,min(depth,6-t),weight,mix)
            q.append(order);risks.append(risk)
        available=oh+a0
        if t>=2:events.append(demand[t]>available)
        oh=np.maximum(0,available-demand[t])
        if t<6:a0,a1=a1,order
        else:a0=a1
    return np.stack(q),np.stack(risks),np.stack(events)

def counts(risk,event):
    idx=np.rint(risk*sr.DRAWS).astype(int).ravel()
    return np.stack([np.bincount(idx,minlength=BINS),np.bincount(idx,weights=event.ravel(),minlength=BINS)])

def fit_calibration(history):
    """Fit exclusively on completed earlier folds. Shrink sparse probabilities."""
    if not history: return np.linspace(0,1,BINS)
    n,k=np.sum(history,axis=0)
    x=np.linspace(0,1,BINS)
    # 20 observations of prior at each discrete probability avoid empty-bin extremes.
    return IsotonicRegression(y_min=0,y_max=1,out_of_bounds="clip").fit_transform(x,(k+20*x)/(n+20),sample_weight=n+20)

def metrics(c,cal):
    n,k=c
    total=n.sum()
    return {"brier":float((n*cal**2-2*k*cal+k).sum()/total),
            "pred":float((n*cal).sum()/total),"actual":float(k.sum()/total),"n":int(total)}

def summarize(q,d,opening):
    results=[simulate(q[:,i],d[:,i],*(a[i] for a in opening)) for i in range(d.shape[1])]
    return {"cost":float(np.mean([r.scored_cost for r in results])),"holding":float(np.mean([r.scored_holding for r in results])),
            "lost":float(np.mean([r.lost_units_scored for r in results])),"fill":float(np.mean([r.fill_rate_scored for r in results]))}

def run(root,out):
    started=time.monotonic();out=Path(out);out.mkdir(parents=True,exist_ok=False)
    ds=old.load_dataset();_,r=old.run_organizer_benchmark(ds);assert abs(r.scored_cost-4334)<1e-6
    y=np.hstack([ds.history,ds.game_sales]);c,woy,_=old.full_panel(ds)
    model=h.Hierarchy(c,woy,ds);cache=base.cache_for("causal-opus",root,model,ds)
    def prepare(o):
        arrays=base.load_fold("causal-opus",cache,model,ds,o)
        p=base.FoldPolicy("causal-opus",arrays,model,o)
        d,opening=scenario_arrays(list(h.scenarios(y,c,o))) if o!=157 else (ds.game_sales.T[:,None,:],tuple(a[None] for a in (ds.on_hand0,ds.pipe_w1,ds.pipe_w2)))
        if o!=157:d=d[:,::3];opening=tuple(a[::3] for a in opening)
        return arrays,p,d,opening,flags(c,o)
    def fold(p,j,specs,verify=False):
        arrays,policy,d,opening,f=p
        _,anchor=FROZEN_ANCHORS[j]
        target,fc=policy.target(anchor)
        controls={"fixed":(1.,0.,1.),"global95":(.95,0.,1.),"adaptive":(1.,.25,1.2)}
        paths={};row={}
        for s in specs:
            if isinstance(s,str) and s in controls:
                tg=adjust(target,*f,controls[s])
                def execute(x):return sr.rollout(x,opening,fc,tg)
            else:
                single=isinstance(s,str)
                mode,spread,depth,weight,mix=(s.split("_")[1],.6,1,1.,.5) if single else s
                key=(mode,spread)
                if key not in paths:
                    forecast,pred=sr.forecast_components(arrays,anchor,mode)
                    paths[key]=(forecast,extend_draws(forecast,sr.residual_paths(arrays["actual"],pred),spread))
                forecast,draw=paths[key]
                if single:
                    def execute(x):return sr.rollout(x,opening,forecast,target,draw[:,:,:,:3],ALPHA,mix)
                else:
                    def execute(x):return rollout(x,opening,forecast,target,draw,depth,weight,mix)
            q,risk,event=execute(d)
            result=summarize(q,d,opening)
            if verify:
                assert abs(independent_simulate(q[:,0],d[:,0],*(a[0] for a in opening))[3]-result["cost"])<1e-6
                for k in range(6):
                    changed=d.copy();changed[k:]+=100
                    z,_,_=execute(changed)
                    np.testing.assert_array_equal(q[:k+1],z[:k+1])
                assert np.allclose(simulate(q[:,0],d[:,0],*(a[0] for a in opening)).weekly_total[:2],[380.6,533.2])
            row[s]=(result,counts(risk,event) if risk is not None else None)
        return row
    specs=(*CONTROLS,*SPECS)
    folds=[prepare(o) for o in old.TRAIN_ORIGINS]
    tables={j:[] for j in range(len(FROZEN_ANCHORS))}
    for i,p in enumerate(folds):
        for j in tables:tables[j].append(fold(p,j,specs))
        print("VN2_MULTISTAGE_PROGRESS",i+1,len(folds),flush=True)
    def mean(rows,s):return float(np.mean([r[s][0]["cost"] for r in rows]))
    assert abs(mean(tables[0],"fixed")-4409.8291169056065)<1e-6
    assert abs(mean(tables[0],"single_weights")-4385.560367657799)<1e-6
    groups={k:(k,) for k in CONTROLS}
    groups.update({f"multi_{mode}":tuple(s for s in SPECS if s[0]==mode) for mode in ("original","weights")})
    forward={};raw=np.linspace(0,1,BINS)
    for name,options in groups.items():
        rows=[]
        for i,j in zip(range(3,8),FROZEN_FORWARD):
            past=tables[j][:i]
            s=min(options,key=lambda x:mean(past,x))
            result,cnt=tables[j][i][s]
            row={"spec":s,"cost":result["cost"]}
            if cnt is not None:
                cal=fit_calibration([r[s][1] for r in past])
                row.update(raw=metrics(cnt,raw),calibrated=metrics(cnt,cal))
            rows.append(row)
        forward[name]={"mean":float(np.mean([r["cost"] for r in rows])),"folds":rows}
    selected_family=min(groups,key=lambda k:forward[k]["mean"])
    frozen={name:min(options,key=lambda s:mean(tables[0],s)) for name,options in groups.items()}
    maps={name:fit_calibration([r[s][1] for r in tables[0]]) for name,s in frozen.items() if tables[0][0][s][1] is not None}
    manifest={"selected_family":selected_family,"forward":forward,"selected":frozen,"candidate_count":len(specs),
              "cv_evaluations":len(folds)*len(tables)*len(specs),"calibration_maps":{k:v.tolist() for k,v in maps.items()}}
    (out/"frozen.json").write_text(json.dumps(manifest,indent=2))
    chosen=tuple(dict.fromkeys(frozen.values()))
    hold=[fold(prepare(o),0,chosen) for o in old.HOLDOUT]
    replay=fold(prepare(157),0,chosen,True)
    result={}
    for name,s in frozen.items():
        row={"spec":s,"cv_cost":mean(tables[0],s),"holdout_cost":mean(hold,s),"replay":replay[s][0]}
        if name in maps:
            row["risk"]={label:{"raw":metrics(cnt,raw),"calibrated":metrics(cnt,maps[name])}
                         for label,cnt in [("holdout1",hold[0][s][1]),("holdout2",hold[1][s][1]),("replay",replay[s][1])]}
        result[name]=row
    for name,value in (("fixed",3631.8),("global95",3600.8),("adaptive",3661.4),("single_weights",3641.6)):
        assert abs(result[name]["replay"]["cost"]-value)<1e-6
    stats=cache.summary();assert stats["hits"]==11 and stats["misses"]==0 and stats["required"]
    report=manifest|{"results":result,"cache":stats,"elapsed_seconds":time.monotonic()-started,"draws":sr.DRAWS,
       "validity":"retrospective observed-sales proxy; calibration fitted only on prior CV folds; later demand extrapolated, shared open-loop future orders, only first order executed"}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print("VN2_MULTISTAGE_REPORT "+json.dumps(report),flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--forecast-cache",required=True)
    p.add_argument("--out-dir",required=True)
    a=p.parse_args();run(a.forecast_cache,a.out_dir)

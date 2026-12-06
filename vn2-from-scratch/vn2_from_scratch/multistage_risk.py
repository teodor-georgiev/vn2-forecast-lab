"""Rolling open-loop stochastic replenishment with prior-fold risk calibration.

All future planned orders are shared across demand paths. Only the first
order is executed. Beyond the three cached horizons, persistence of the
third-horizon forecast and rotated residual paths are explicit approximations.
"""
from __future__ import annotations
import argparse,hashlib,itertools,json,time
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
# Exact matched residual paths and depth/mix controls, with a separate
# shortage-aversion arm. Search objective only; reporting uses official costs.
MATCHED=tuple(("weights",.6,d,1.,m) for d,m in itertools.product((2,3),(.5,1.)))
LONG_HORIZON=tuple(("weights",.6,6,1.,m) for m in (.5,1.))
JOINT_SPECS=tuple(("joint",*v,p) for v,p in itertools.product((*MATCHED,*LONG_HORIZON),(1.,1.5)))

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

def vector_cost(initial,draw,orders,weight,penalty=1.):
    """Integer open-loop orders shared by all paths; no pathwise foresight."""
    stock=np.asarray(initial,float)
    if stock.ndim==2:
        stock=np.broadcast_to(stock[:,None,:],(stock.shape[0],draw.shape[0],stock.shape[1])).copy()
    if stock.ndim!=3 or stock.shape[1:]!=draw.shape[:2]:
        raise ValueError("initial inventory must align with scenario and SKU axes")
    total=np.zeros_like(stock)
    for k,q in enumerate(orders):
        net=stock+q[:,None]-draw[None,:,:,2+k]
        total+=(weight**k)*(HOLDING_COST*np.maximum(net,0)+penalty*SHORTAGE_COST*np.maximum(-net,0))
        stock=np.maximum(net,0)
    return total.mean(axis=1)

def joint_plan(initial,draw,anchor,depth,weight,mix,penalty):
    """Greedy warm start followed by three bounded integer coordinate sweeps."""
    stock=initial.copy()
    orders=[]
    for k in range(depth):
        need=draw[None,:,:,2+k]-stock
        q=np.maximum(0,np.rint(quantile(need)))
        if k==0:
            q=np.maximum(0,np.rint((1-mix)*anchor+mix*q))
        orders.append(q)
        stock=np.maximum(0,stock+q[:,None]-draw[None,:,:,2+k])
    best=vector_cost(initial,draw,orders,weight,penalty)
    warm=best.copy()
    for _ in range(3):
        for k in range(depth):
            start=orders[k].copy()
            scale=draw[:,:,2+k].mean(axis=0)[None,:]
            step=np.maximum(1,np.rint(.5*scale))
            candidates=(np.zeros_like(start),start-step,start+step,start-2,start-1,start+1,start+2,
                        np.broadcast_to(np.rint(.75*scale),start.shape),
                        np.broadcast_to(np.rint(scale),start.shape),
                        np.broadcast_to(np.rint(1.5*scale),start.shape),
                        np.broadcast_to(np.rint(2.*scale),start.shape))
            chosen=start.copy()
            for v in candidates:
                trial=np.maximum(0,np.rint(v))
                if k==0:
                    trial=np.maximum(0,np.rint((1-mix)*start+mix*trial))
                orders[k]=trial
                loss=vector_cost(initial,draw,orders,weight,penalty)
                use=loss<best-1e-10
                chosen=np.where(use,trial,chosen)
                best=np.where(use,loss,best)
            orders[k]=chosen
    return np.stack(orders),warm,best

def decide_joint(draw,oh,a0,a1,anchor,depth,weight,mix,penalty,*,backend='numpy'):
    initial=np.maximum(0,np.maximum(0,oh[:,None]+a0[:,None]-draw[None,:,:,0])
                       +a1[:,None]-draw[None,:,:,1])
    if backend=="numba":
        from .joint_fused import fused_joint
        q,_,_=fused_joint(initial,draw,anchor,depth,weight,mix,penalty)
    elif backend=="numpy":
        q,_,_=joint_plan(initial,draw,anchor,depth,weight,mix,penalty)
    else:
        raise ValueError("unknown joint backend")
    risk=(draw[None,:,:,2]-initial>q[0,:,None]).mean(axis=1)
    return q[0],risk

def extend_draws(fc,residual,spread):
    # No t+1 forecast is available at t. Repeat the last known horizon and
    # deterministically rotate residual paths to approximate further horizons.
    out=[]
    for f in fc:
        d=sr.sample_paths(f,residual,spread)
        more=[np.maximum(0,np.rint(f[None,:,2]+spread*np.roll(residual[:,:,2],shift,axis=0))) for shift in (7,13,19,25,31)]
        out.append(np.concatenate([d,np.stack(more,axis=2)],axis=2))
    return np.stack(out)

def rollout(demand,opening,fc,target,draw,depth,weight,mix,*,joint_penalty=None,joint_backend='numpy'):
    oh,a0,a1=[np.array(x,float,copy=True) for x in opening]
    q=[];risks=[];events=[]
    for t in range(8):
        if t<6:
            projected=np.maximum(0,np.maximum(0,oh+a0-fc[t,:,0])+a1-fc[t,:,1])
            anchor=np.maximum(0,np.rint(target[t]-projected))
            if joint_penalty is None:
                order,risk=decide(draw[t],oh,a0,a1,anchor,min(depth,6-t),weight,mix)
            else:
                order,risk=decide_joint(draw[t],oh,a0,a1,anchor,min(depth,6-t),weight,mix,joint_penalty,backend=joint_backend)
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

def run(root,out,*,joint_only=False,joint_backend='numpy'):
    started=time.monotonic();out=Path(out);out.mkdir(parents=True,exist_ok=False)
    ds=old.load_dataset()
    if not joint_only:
        _,r=old.run_organizer_benchmark(ds);assert abs(r.scored_cost-4334)<1e-6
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
                joint=not single and s[0]=="joint"
                mode,spread,depth,weight,mix=(s.split("_")[1],.6,1,1.,.5) if single else (s[1:6] if joint else s)
                key=(mode,spread)
                if key not in paths:
                    forecast,pred=sr.forecast_components(arrays,anchor,mode)
                    paths[key]=(forecast,extend_draws(forecast,sr.residual_paths(arrays["actual"],pred),spread))
                forecast,draw=paths[key]
                if single:
                    def execute(x):return sr.rollout(x,opening,forecast,target,draw[:,:,:,:3],ALPHA,mix)
                else:
                    def execute(x):return rollout(x,opening,forecast,target,draw,depth,weight,mix,joint_penalty=s[-1] if joint else None,joint_backend=joint_backend)
            q,risk,event=execute(d)
            result=summarize(q,d,opening)
            if joint_only:
                assert np.all(np.isfinite(q)) and np.all(q>=0) and np.all(q==np.rint(q))
                result['orders_sha256']=hashlib.sha256(np.ascontiguousarray(q,dtype='<i8').tobytes()).hexdigest()
            if verify:
                assert abs(independent_simulate(q[:,0],d[:,0],*(a[0] for a in opening))[3]-result["cost"])<1e-6
                for k in range(6):
                    changed=d.copy();changed[k:]+=100
                    z,_,_=execute(changed)
                    np.testing.assert_array_equal(q[:k+1],z[:k+1])
                assert np.allclose(simulate(q[:,0],d[:,0],*(a[0] for a in opening)).weekly_total[:2],[380.6,533.2])
            row[s]=(result,counts(risk,event) if risk is not None else None)
        return row
    specs=(*CONTROLS,*MATCHED,*JOINT_SPECS) if joint_only else (*CONTROLS,*SPECS)
    folds=[prepare(o) for o in old.TRAIN_ORIGINS]
    tables={j:[] for j in range(len(FROZEN_ANCHORS))}
    for i,p in enumerate(folds):
        for j in tables:tables[j].append(fold(p,j,specs))
        print("VN2_MULTISTAGE_PROGRESS",i+1,len(folds),flush=True)
    def mean(rows,s):return float(np.mean([r[s][0]["cost"] for r in rows]))
    assert abs(mean(tables[0],"fixed")-4409.8291169056065)<1e-6
    assert abs(mean(tables[0],"single_weights")-4385.560367657799)<1e-6
    groups={k:(k,) for k in CONTROLS}
    if joint_only:
        groups.update({"matched_multi":MATCHED,
                       "joint_cost":tuple(s for s in JOINT_SPECS if s[-1]==1.),
                       "joint_risk":tuple(s for s in JOINT_SPECS if s[-1]==1.5)})
    else:
        groups.update({f"multi_{mode}":tuple(s for s in SPECS if s[0]==mode) for mode in ("original","weights")})
    forward={};raw=np.linspace(0,1,BINS)
    for name,options in groups.items():
        rows=[]
        for i,j in zip(range(3,8),FROZEN_FORWARD):
            past=tables[j][:i]
            s=min(options,key=lambda x:mean(past,x))
            result,cnt=tables[j][i][s]
            row={"spec":s,"cost":result["cost"],"fill":result["fill"],"holding":result["holding"],"lost":result["lost"]}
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
    if joint_only:
        stats=cache.summary()
        assert stats["hits"]==8 and stats["misses"]==0 and stats["required"]
        paired=[{"anchor":j,"origin":int(o),"spec":s,"metrics":tables[j][i][s][0]}
                for j in tables for i,o in enumerate(old.TRAIN_ORIGINS) for s in specs]
        report=manifest|{"cache":stats,"elapsed_seconds":time.monotonic()-started,"draws":sr.DRAWS,
                         "paired":paired,"joint_backend":joint_backend,"validity":"Previously explored chronological CV only; no reserved holdout or game scoring. Matched paths, unequal search budgets; shortage penalty is a soft objective, not guaranteed fill."}
        (out/"report.json").write_text(json.dumps(report,indent=2))
        print("VN2_JOINT_REPORT "+json.dumps({k:v for k,v in report.items() if k!="paired"}),flush=True)
        return report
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
    p.add_argument("--joint-only",action="store_true",help="Development folds only; do not score holdout or replay")
    p.add_argument("--joint-backend",choices=("numpy","numba"),default="numpy")
    a=p.parse_args();run(a.forecast_cache,a.out_dir,joint_only=a.joint_only,joint_backend=a.joint_backend)

"""Stockout risk and expected single-arrival cost using causal residual paths.

The three lead-time demand components are sampled jointly from the existing
inner chronological calibration forecasts. Historical censored labels never
become observed residuals. The order arrives in t+2, before that week's demand.
"""
from __future__ import annotations
import argparse,itertools,json,time
from pathlib import Path
import numpy as np
from . import policy_search as base
from . import ensemble_sweep as old
from . import hierarchical_research as h
from . import opus_research as op
from .availability_target import FROZEN_ANCHORS,FROZEN_FORWARD,flags,adjust
from .batch_policy import scenario_arrays
from .weekly_inventory import orders_for
from .simulator import simulate
from .verify import independent_simulate
from .sku_policy import segments as sku_segments

MODES=("original","bias","weights","bias_weights")
# 72 bounded policies; alpha=5/6 minimizes single-week official expected cost.
SPECS=[(m,s,a,mix) for m,s,a,mix in itertools.product(MODES,(.6,1.,1.4),(.55,.7,5/6),(.5,1.))]
CONTROLS=("fixed","global95","adaptive")
# Complete paths plus eight pooled draws, with sparse SKU fallback.
DRAWS=128
SEGMENT_ALPHA_LEVELS=(.75,.8,5/6,.9)

def segment_specs(n_groups, count=24):
    """Small deterministic SKU-segment critical-fractile experiment."""
    baseline=tuple(float(5/6) for _ in range(n_groups))
    rows=[baseline]
    seen={baseline}
    for g in range(n_groups):
        for alpha in (.75,.9):
            v=list(baseline);v[g]=float(alpha);v=tuple(v)
            if v not in seen: rows.append(v);seen.add(v)
    rng=np.random.default_rng(20261206)
    while len(rows)<count:
        v=tuple(float(x) for x in rng.choice(SEGMENT_ALPHA_LEVELS,size=n_groups))
        if v not in seen: rows.append(v);seen.add(v)
    return [("segment",v,.6,.5) for v in rows]

def forecast_components(arrays,anchor,mode):
    _,family,share,seasonal,*_=anchor
    assert family=="diverse"
    keys=("seasonal","lgb_mean","cb_mean")
    inner=np.stack([arrays["inner_"+k] for k in keys])
    outer=np.stack([arrays["outer_"+k] for k in keys])
    actual=arrays["actual"]
    w=np.array([seasonal,(1-seasonal)*share,(1-seasonal)*(1-share)])[:,None,None]
    if "weights" in mode:
        # SKU/horizon skill on prior inner calibration only, shrunk toward global blend.
        valid=np.isfinite(actual)
        n=valid.sum(axis=0)
        err=np.where(valid[None],abs(inner-actual[None]),0.).sum(axis=1)
        pooled=err.sum(axis=1)/np.maximum(1,n.sum(axis=0))[None,:]
        mae=(err+12*pooled[:,None,:])/(n[None]+12)
        skill=w/np.maximum(.3,mae)
        skill/=skill.sum(axis=0)
        w=.5*w+.5*skill
    pred=(inner*w[:,None]).sum(axis=0)
    fc=(outer*w[:,None]).sum(axis=0)
    if "bias" in mode:
        residual=np.where(np.isfinite(actual),actual-pred,0.)
        n=np.isfinite(actual).sum(axis=0)
        pooled=residual.sum(axis=(0,1))/np.maximum(1,n.sum(axis=0))
        bias=(residual.sum(axis=0)+12*pooled)/(n+12)
        # Bound local correction to avoid severe inflation on sparse SKUs.
        level=fc.mean(axis=0)
        bias=np.clip(bias,-.5*(level+1),.5*(level+1))
        pred=np.maximum(0,pred+bias)
        fc=np.maximum(0,fc+bias)
    return fc,pred

def residual_paths(actual,pred):
    residual=np.where(np.isfinite(actual),actual-pred,np.nan)
    sigma=op.residual_sigma(actual,pred)
    complete=np.isfinite(residual).all(axis=2)
    pool=(residual/sigma[None])[complete]
    if len(pool)==0:
        pool=np.zeros((1,3))
    # Deterministic pooled complete paths. No missing future labels enter the pool.
    n=actual.shape[1]
    ix=(np.arange(DRAWS)[:,None]*7919+np.arange(n)[None]*104729)%len(pool)
    paths=pool[ix]*sigma[None]
    k=min(len(residual),DRAWS-8)
    paths[:k]=np.where(complete[:k,:,None],residual[:k],paths[:k])
    return paths

def sample_paths(fc,residual,spread):
    return np.maximum(0,np.rint(fc[None]+spread*residual))

def decide(draw,oh,a0,a1,alpha,anchor,mix):
    # draw (sample, SKU, horizon); oh (evaluation scenario, SKU).
    end1=np.maximum(0,oh[:,None]+a0[:,None]-draw[None,:,:,0])
    end2=np.maximum(0,end1+a1[:,None]-draw[None,:,:,1])
    need=draw[None,:,:,2]-end2
    # Under absolute piecewise-linear holding/shortage loss this empirical
    # quantile is the integer order minimizing the corresponding asymmetric cost.
    alpha=np.asarray(alpha,float)
    if alpha.ndim==0:
        k=int(np.clip(np.ceil(float(alpha)*draw.shape[0])-1,0,draw.shape[0]-1))
        optimal=np.maximum(0,np.partition(need,k,axis=1)[:,k])
    else:
        if alpha.shape!=(draw.shape[1],) or not np.isfinite(alpha).all() or np.any((alpha<=0)|(alpha>=1)):
            raise ValueError("SKU alpha must be a finite vector in (0,1)")
        k=np.clip(np.ceil(alpha*draw.shape[0]).astype(int)-1,0,draw.shape[0]-1)
        ordered=np.sort(need,axis=1)
        ix=np.broadcast_to(k[None,None,:],(need.shape[0],1,need.shape[2]))
        optimal=np.maximum(0,np.take_along_axis(ordered,ix,axis=1)[:,0,:])
    q=np.maximum(0,np.rint((1-mix)*anchor+mix*optimal))
    risk=(need>q[:,None]).mean(axis=1)
    return q,risk

def rollout(demand,opening,fc,target,draws=None,alpha=5/6,mix=1.):
    oh,a0,a1=[np.array(x,float,copy=True) for x in opening]
    q=[];risks=[];events=[]
    for t in range(8):
        if t<6:
            projected=np.maximum(0,np.maximum(0,oh+a0-fc[t,:,0])+a1-fc[t,:,1])
            anchor=np.maximum(0,np.rint(target[t]-projected))
            if draws is None:
                order=anchor
                risk=None
            else:
                order,risk=decide(draws[t],oh,a0,a1,alpha,anchor,mix)
            q.append(order)
            if risk is not None: risks.append(risk)
        available=oh+a0
        if t>=2: events.append(demand[t]>available)
        oh=np.maximum(0,available-demand[t])
        if t<6: a0,a1=a1,order
        else: a0=a1
    return np.stack(q),np.stack(risks) if risks else None,np.stack(events)

def evaluate(demand,opening,fc,target,draws=None,alpha=5/6,mix=1.,risk_detail=False):
    q,risk,event=rollout(demand,opening,fc,target,draws,alpha,mix)
    results=[simulate(q[:,i],demand[:,i],*(a[i] for a in opening)) for i in range(demand.shape[1])]
    result={"cost":float(np.mean([r.scored_cost for r in results])),"holding":float(np.mean([r.scored_holding for r in results])),
            "lost":float(np.mean([r.lost_units_scored for r in results])),"fill":float(np.mean([r.fill_rate_scored for r in results]))}
    if risk_detail and risk is not None:
        result["risk_brier"]=float(np.mean((risk-event)**2))
        result["risk_mean"]=float(risk.mean())
        result["event_mean"]=float(event.mean())
        result["risk_bins"]=[]
        for lo,hi in zip((0,.2,.4,.6,.8),(.2,.4,.6,.8,1.00001)):
            take=(risk>=lo)&(risk<hi)
            if take.any(): result["risk_bins"].append({"lo":lo,"n":int(take.sum()),"pred":float(risk[take].mean()),"actual":float(event[take].mean())})
    return result,q

def run(root,out):
    started=time.monotonic();out=Path(out);out.mkdir(parents=True,exist_ok=False)
    ds=old.load_dataset();_,r=old.run_organizer_benchmark(ds);assert abs(r.scored_cost-4334)<1e-6
    y=np.hstack([ds.history,ds.game_sales]);c,woy,_=old.full_panel(ds)
    model=h.Hierarchy(c,woy,ds);cache=base.cache_for("causal-opus",root,model,ds)
    segment_ids=sku_segments(model)
    segment_candidates=segment_specs(int(segment_ids.max())+1)
    def prepare(o,stress=False):
        arrays=base.load_fold("causal-opus",cache,model,ds,o)
        p=base.FoldPolicy("causal-opus",arrays,model,o)
        d,opening=scenario_arrays(list(h.scenarios(y,c,o))) if o!=157 else (ds.game_sales.T[:,None,:],tuple(a[None] for a in (ds.on_hand0,ds.pipe_w1,ds.pipe_w2)))
        # Nominal scenarios only for primary objective; identical to previous benchmark.
        if o!=157 and not stress: d=d[:,::3];opening=tuple(a[::3] for a in opening)
        return arrays,p,d,opening,flags(c,o)
    def fold(p,anchor_idx,specs,detail=False):
        arrays,policy,d,opening,f=p
        _,anchor=FROZEN_ANCHORS[anchor_idx]
        target,fc=policy.target(anchor)
        controls={"fixed":(1.,0.,1.),"global95":(.95,0.,1.),"adaptive":(1.,.25,1.2)}
        paths={};row={}
        for spec in specs:
            if isinstance(spec,str):
                t=adjust(target,*f,controls[spec]);forecast=fc;draw=None;alpha=5/6;mix=1.
            else:
                if spec[0]=="segment":
                    _,alpha_by_segment,spread,mix=spec
                    mode="weights"
                    alpha=np.asarray(alpha_by_segment,float)[segment_ids]
                else:
                    mode,spread,alpha,mix=spec
                key=(mode,spread)
                if key not in paths:
                    forecast,pred=forecast_components(arrays,anchor,mode)
                    residual=residual_paths(arrays["actual"],pred)
                    paths[key]=(forecast,np.stack([sample_paths(x,residual,spread) for x in forecast]))
                forecast,draw=paths[key];t=target
            result,q=evaluate(d,opening,forecast,t,draw,alpha,mix,detail)
            if detail and d.shape[1]==1:
                assert abs(independent_simulate(q[:,0],d[:,0],*(a[0] for a in opening))[3]-result["cost"])<1e-6
                for k in range(6):
                    changed=d.copy();changed[k:]+=100
                    z,_,_=rollout(changed,opening,forecast,t,draw,alpha,mix)
                    np.testing.assert_array_equal(q[:k+1],z[:k+1])
                assert np.allclose(simulate(q[:,0],d[:,0],*(a[0] for a in opening)).weekly_total[:2],[380.6,533.2])
            row[spec]=result
        return row
    specs=(*CONTROLS,*SPECS,*segment_candidates)
    folds=[prepare(o) for o in old.TRAIN_ORIGINS]
    tables={j:[fold(p,j,specs) for p in folds] for j in range(len(FROZEN_ANCHORS))}
    def mean(rows,s):return float(np.mean([r[s]["cost"] for r in rows]))
    assert abs(mean(tables[0],"fixed")-4409.8291169056065)<1e-6
    groups={k:tuple(s for s in SPECS if s[0]==k) for k in MODES}
    groups["segment_alpha"]=tuple(segment_candidates)
    groups.update({k:(k,) for k in CONTROLS})
    forward={}
    for name,options in groups.items():
        rows=[]
        for i,j in zip(range(3,8),FROZEN_FORWARD):
            chosen=min(options,key=lambda s:mean(tables[j][:i],s))
            rows.append({"spec":chosen,"cost":tables[j][i][chosen]["cost"]})
        forward[name]={"mean":float(np.mean([r["cost"] for r in rows])),"folds":rows}
    selected_family=min(groups,key=lambda k:forward[k]["mean"])
    frozen={name:min(options,key=lambda s:mean(tables[0],s)) for name,options in groups.items()}
    # Evaluate the prequentially selected inventory policies on all nine demand
    # scenarios as a stress diagnostic; these scores do not affect selection.
    stress_forward={}
    for name in ("weights","segment_alpha"):
        rows=[]
        options=groups[name]
        for i,j in zip(range(3,8),FROZEN_FORWARD):
            chosen=min(options,key=lambda s:mean(tables[j][:i],s))
            p=prepare(old.TRAIN_ORIGINS[i],stress=True)
            rows.append(fold(p,j,(chosen,))[chosen])
        stress_forward[name]={"mean_cost":float(np.mean([x["cost"] for x in rows])),
                              "mean_fill":float(np.mean([x["fill"] for x in rows])),
                              "mean_holding":float(np.mean([x["holding"] for x in rows])),
                              "mean_lost":float(np.mean([x["lost"] for x in rows])),
                              "folds":rows}
    manifest={"selected_family":selected_family,"forward":forward,"selected":frozen,"candidate_count":len(specs),"cv_evaluations":len(folds)*len(tables)*len(specs),"segment_group_count":int(segment_ids.max())+1,"segment_alpha_candidates":len(segment_candidates)}
    (out/"frozen.json").write_text(json.dumps(manifest,indent=2))
    chosen=tuple(dict.fromkeys(frozen.values()))
    hold=[fold(prepare(o),0,chosen,True) for o in old.HOLDOUT]
    replay=fold(prepare(157),0,chosen,True)
    result={name:{"spec":s,"cv_cost":mean(tables[0],s),"holdout_cost":mean(hold,s),"holdout_risk":[r[s] for r in hold],"replay":replay[s]} for name,s in frozen.items()}
    assert abs(result["fixed"]["replay"]["cost"]-3631.8)<1e-6
    assert abs(result["global95"]["replay"]["cost"]-3600.8)<1e-6
    assert abs(result["adaptive"]["replay"]["cost"]-3661.4)<1e-6
    stats=cache.summary();assert stats["hits"]>=11 and stats["misses"]==0 and stats["required"]
    report=manifest|{"results":result,"stress_forward":stress_forward,"cache":stats,"elapsed_seconds":time.monotonic()-started,
                     "validity":"retrospective; historical availability mask and observed-sales proxy; stress-forward uses all nine demand scenarios and is diagnostic only; risk is conditional simulated shortage probability, not original supplier stockout flag",
                     "draws":DRAWS}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print("VN2_STOCKOUT_RISK_REPORT "+json.dumps(report),flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--forecast-cache",required=True)
    p.add_argument("--out-dir",required=True)
    a=p.parse_args();run(a.forecast_cache,a.out_dir)

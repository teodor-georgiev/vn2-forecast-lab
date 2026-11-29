"""Choose independent SKU policies with chronological shrinkage validation.

Nominal historical costs select policies. Demand stress remains diagnostic.
All predictions are supplied by the existing strict numeric forecast cache.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
from . import policy_search as base
from . import ensemble_sweep as old
from . import hierarchical_research as h
from . import opus_research as op
from .batch_policy import scenario_arrays
from .config import HOLDING_COST, SHORTAGE_COST
from .simulator import simulate
from .verify import independent_simulate
from .progress import Progress

MODES=("global","segment",0.,.25,.5,.75,1.)
LANES=("hierarchy","causal-opus")

def series_cost(target,demand,opening,fc=None):
    """Same causal stock flow as batch_policy; retain individual SKU costs."""
    target=np.asarray(target,float)
    if demand.ndim!=3 or demand.shape[0]!=8 or demand.shape[1]!=9:
        raise ValueError("expected nine ordered historical scenarios")
    if target.shape!=(6,demand.shape[-1]) or not np.isfinite(target).all():
        raise ValueError("invalid targets")
    oh,a0,a1=opening
    cost=np.zeros_like(oh,dtype=float)
    for t in range(8):
        if t<6:
            if fc is None:
                q=np.maximum(0,np.rint(target[t]-oh-a0-a1))
            else:
                end1=np.maximum(0,oh+a0-fc[t,:,0])
                end2=np.maximum(0,end1+a1-fc[t,:,1])
                q=np.maximum(0,np.rint(target[t]-end2))
        avail=oh+a0
        oh=np.maximum(0,avail-demand[t])
        if t>=2:
            cost+=HOLDING_COST*oh+SHORTAGE_COST*np.maximum(0,demand[t]-avail)
        if t<6:
            a0,a1=a1,q
        else:
            a0=a1
    return cost[::3].mean(axis=0),cost.mean(axis=0)

def choose(costs,groups,mode):
    """Return one candidate index per SKU using only supplied training folds."""
    costs=np.asarray(costs,float)
    groups=np.asarray(groups)
    if costs.ndim!=3 or not len(costs) or costs.shape[2]!=len(groups) or not np.isfinite(costs).all():
        raise ValueError("invalid training costs")
    m=costs.mean(axis=0)
    if mode=="global":
        return np.full(len(groups),np.argmin(m.sum(axis=1)),dtype=int)
    scale=np.maximum(1,m.mean(axis=0))
    score=np.empty_like(m)
    for g in np.unique(groups):
        mask=groups==g
        group=m[:,mask].sum(axis=1)/scale[mask].sum()
        if mode=="segment":
            score[:,mask]=group[:,None]
        elif isinstance(mode,(int,float)) and 0<=mode<=1:
            score[:,mask]=(1-mode)*m[:,mask]/scale[mask]+mode*group[:,None]
        else:
            raise ValueError("invalid shrinkage")
    return score.argmin(axis=0)

def selected_cost(costs,choices):
    return costs[...,choices,np.arange(len(choices))].sum(axis=-1)

def select_modes(costs,groups):
    if len(costs)!=8:
        raise ValueError("eight historical folds required")
    rows=[]
    for mode in MODES:
        forward=[float(selected_cost(costs[i],choose(costs[:i],groups,mode))) for i in range(3,8)]
        rows.append({"mode":mode,"cost":float(np.mean(forward)),"fold_costs":forward})
    selected=min(rows,key=lambda r:r["cost"])["mode"]
    return {"selected":selected,"choices":choose(costs,groups,selected),"prequential":rows}

def segments(model):
    origin=old.TRAIN_ORIGINS[0]
    hist=model.c[:,max(0,origin-52):origin]
    level=old.mean(hist)
    volume=np.searchsorted(np.quantile(level,[.25,.5,.75]),level,side="right")
    count=np.isfinite(hist).sum(axis=1)
    intermittent=np.divide((hist==0).sum(axis=1),count,out=np.zeros(len(level)),where=count>0)>=.5
    return 2*volume+intermittent.astype(int)

def prior_winners(path,lane):
    """Rerank all 50k previous configurations by mean historical CV cost."""
    expected=base.candidates(lane)
    with np.load(path,allow_pickle=False) as data:
        if data["cost"].shape!=(8,50000) or tuple(data["origins"])!=tuple(old.TRAIN_ORIGINS):
            raise ValueError("unexpected prior CV geometry")
        specs=[tuple(json.loads(x)) for x in data["specs"]]
        if specs!=expected:
            raise ValueError("prior candidate manifest mismatch")
        scores=data["cost"].mean(axis=0)
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite prior scores")
        ids=np.argsort(scores,kind="stable")[:16]
        return [(specs[i],float(scores[i])) for i in ids]

def run(root,prior,out,budget=512):
    if not 100<=budget<=2048:
        raise ValueError("bounded candidate library required")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    ds=old.load_dataset()
    _,baseline=old.run_organizer_benchmark(ds)
    assert abs(baseline.scored_cost-4334)<1e-6
    y=np.hstack([ds.history,ds.game_sales])
    c,woy,_=old.full_panel(ds)
    model=h.Hierarchy(c,woy,ds)
    groups=segments(model)
    caches={lane:base.cache_for(lane,root,model,ds) for lane in LANES}
    prior_rows={lane:prior_winners(Path(prior)/lane/"cv_scores.npz",lane) for lane in LANES}
    specs=list(dict.fromkeys((lane,sp) for lane in LANES for sp in
                base.candidates(lane,budget)+[x[0] for x in prior_rows[lane]]))
    n,k=len(groups),len(specs)
    def policies(origin):
        return {lane:base.FoldPolicy(lane,base.load_fold(lane,caches[lane],model,ds,origin),model,origin)
                for lane in LANES}
    def fold(origin):
        ps=policies(origin)
        demand,opening=scenario_arrays(list(h.scenarios(y,c,origin)))
        nominal=np.empty((k,n))
        stress=np.empty_like(nominal)
        for j,(lane,sp) in enumerate(specs):
            target,fc=ps[lane].target(sp)
            nominal[j],stress[j]=series_cost(target,demand,opening,fc)
        return nominal,stress
    with Progress(out/"progress.json") as p:
        started=time.monotonic()
        cv=[];stress=[]
        for i,origin in enumerate(old.TRAIN_ORIGINS):
            a,b=fold(origin)
            cv.append(a);stress.append(b)
            p.update("cv_sku_costs",i+1,8,candidates=k)
            print("VN2_SKU_PROGRESS "+json.dumps(p.data),flush=True)
        cv=np.stack(cv);stress=np.stack(stress)
        selection=select_modes(cv,groups)
        choices={"global":choose(cv,groups,"global"),"segment":choose(cv,groups,"segment"),
                 "forward_selected":selection["choices"]}
        anchors={"incumbent":("causal-opus",("o_anchor",*op.BASELINE)),
                 "published_opus":("causal-opus",("o_anchor",*op.PUBLISHED_OPUS))}
        for name,sp in anchors.items():
            choices[name]=np.full(n,specs.index(sp),dtype=int)
        for lane in LANES:
            choices["prior_mean_"+lane]=np.full(n,specs.index((lane,prior_rows[lane][0][0])),dtype=int)
        frozen={"objective":"nominal historical CV official cost; stress diagnostic",
                "selected_mode":selection["selected"],"prequential":selection["prequential"],
                "specs":[[lane,list(sp)] for lane,sp in specs],
                "choices":{name:a.tolist() for name,a in choices.items()},
                "prior_mean_winners":{lane:{"spec":list(rows[0][0]),"cv_stress_mean":rows[0][1]} for lane,rows in prior_rows.items()}}
        (out/"frozen_selection.json").write_text(json.dumps(frozen,indent=2))
        # Historical holdout and replay are opened only after all choices freeze.
        hold=[fold(origin) for origin in old.HOLDOUT]
        ps=policies(157)
        demand=ds.game_sales.T
        opening=[ds.on_hand0,ds.pipe_w1,ds.pipe_w2]
        def orders_for(a,d):
            orders=np.empty((6,n))
            for j in np.unique(a):
                lane,sp=specs[j]
                q=ps[lane].replay_orders(sp,d,opening)
                orders[:,a==j]=q[:,a==j]
            return orders
        rows=[]
        for name,a in choices.items():
            q=orders_for(a,demand)
            for t in range(6):
                changed=demand.copy();changed[t:]+=100
                np.testing.assert_array_equal(orders_for(a,changed)[:t+1],q[:t+1])
            r=simulate(q,demand,*opening)
            assert abs(independent_simulate(q,demand,*opening)[3]-r.scored_cost)<1e-6
            assert np.allclose(r.weekly_total[:2],[380.6,533.2])
            rows.append({"name":name,"policies":int(len(np.unique(a))),
                         "cv_cost":float(selected_cost(cv,a).mean()),
                         "cv_stress_cost":float(selected_cost(stress,a).mean()),
                         "holdout_cost":float(np.mean([selected_cost(x[0],a) for x in hold])),
                         "holdout_stress_cost":float(np.mean([selected_cost(x[1],a) for x in hold])),
                         "replay_cost":r.scored_cost,"holding":r.scored_holding,"lost":r.lost_units_scored,
                         "weekly_holding":r.weekly_holding[2:].tolist(),"weekly_shortage":r.weekly_shortage[2:].tolist(),
                         "fill":r.fill_rate_scored})
        by_name={r["name"]:r for r in rows}
        assert abs(by_name["incumbent"]["replay_cost"]-3775.2)<1e-6
        assert abs(by_name["published_opus"]["replay_cost"]-3670)<1e-6
        stats={lane:cache.summary() for lane,cache in caches.items()}
        assert all(s["hits"]==11 and s["misses"]==0 and s["required"] for s in stats.values())
        report={"validity":"retrospective; historical windows previously exposed",
                "objective":frozen["objective"],"selected_mode":selection["selected"],
                "prequential":selection["prequential"],"candidates":k,"cv_evaluations":8*k,
                "scenario_evaluations":72*k,"cache":stats,"elapsed_seconds":time.monotonic()-started,
                "prior_mean_winners":frozen["prior_mean_winners"],"results":rows}
        (out/"report.json").write_text(json.dumps(report,indent=2))
        p.update("complete",8,8)
        print("VN2_SKU_REPORT "+json.dumps(report),flush=True)
        return report

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--forecast-cache",required=True)
    parser.add_argument("--prior-cv",required=True)
    parser.add_argument("--out-dir",required=True)
    parser.add_argument("--budget",type=int,default=512)
    args=parser.parse_args()
    run(args.forecast_cache,args.prior_cv,args.out_dir,args.budget)

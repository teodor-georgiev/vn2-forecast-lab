"""Calibrate exact SKU global champion without refitting or replay tuning."""
from __future__ import annotations
import argparse,itertools,json,time
from pathlib import Path
import numpy as np
from . import policy_search as base
from . import ensemble_sweep as old
from . import hierarchical_research as h
from . import sku_policy as sku
from .batch_policy import scenario_arrays
from .weekly_inventory import orders_for,ledger
from .simulator import simulate
from .verify import independent_simulate

BASE=(1.,0.,1.)
SPECS=[BASE]+[x for x in itertools.product(
    tuple(round(float(x),2) for x in np.linspace(.7,1.2,11)),
    (0.,.25,.5,.75,1.),(.8,1.,1.2)) if x!=BASE]

def flags(c,origin):
    """Past 26-week availability and observed demand level, never current week."""
    past=[c[:,max(0,t-26):t] for t in range(origin,origin+6)]
    return np.stack([np.isfinite(x).mean(axis=1) for x in past]),np.stack([old.mean(x)<1. for x in past])

def adjust(target,availability,slow,spec):
    scale,discount,slow_factor=spec
    target=np.asarray(target,float);availability=np.asarray(availability,float);slow=np.asarray(slow,bool)
    if target.shape!=availability.shape or target.shape!=slow.shape or target.ndim!=2 or target.shape[0]!=6 or not np.isfinite(target).all() or not np.isfinite(availability).all() or np.any((availability<0)|(availability>1)) or scale<=0 or not 0<=discount<=1 or slow_factor<=0:
        raise ValueError("invalid calibration")
    return target*scale*(1-discount*(1-availability))*np.where(slow,slow_factor,1.)

def choose(scores,allowed=None):
    if scores.ndim!=2 or not len(scores) or scores.shape[1]!=len(SPECS) or not np.isfinite(scores).all():
        raise ValueError("invalid chronological scores")
    avg=scores.mean(axis=0)
    if allowed is not None:
        avg=np.where(allowed,avg,np.inf)
    return int(np.argmin(avg))

FROZEN_ANCHORS=(
    ("causal-opus",("project","diverse",.3,.4,.55,1.22,2,.875,1.05)),
    ("causal-opus",("project","diverse",.2,.6,.6,.92,1,.95,1.2)),
    ("causal-opus",("project","diverse",.1,.5,.55,1.1,1,1.25,1.125)),
)
FROZEN_FORWARD=(1,1,2,0,0)

def run(root,prior,out,fast=False):
    started=time.monotonic()
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    ds=old.load_dataset()
    _,r=old.run_organizer_benchmark(ds); assert abs(r.scored_cost-4334)<1e-6
    y=np.hstack([ds.history,ds.game_sales]);c,woy,_=old.full_panel(ds)
    model=h.Hierarchy(c,woy,ds)
    lanes=("causal-opus",) if fast else sku.LANES
    caches={lane:base.cache_for(lane,root,model,ds) for lane in lanes}
    if fast:
        anchors=list(FROZEN_ANCHORS)
    else:
        prior_rows={lane:sku.prior_winners(Path(prior)/lane/"cv_scores.npz",lane) for lane in lanes}
        anchors=list(dict.fromkeys((lane,sp) for lane in lanes for sp in base.candidates(lane,512)+[x[0] for x in prior_rows[lane]]))
    def prepare(o):
        ps={lane:base.FoldPolicy(lane,base.load_fold(lane,caches[lane],model,ds,o),model,o) for lane in lanes}
        d,opening=scenario_arrays(list(h.scenarios(y,c,o)))
        return ps,d,opening,flags(c,o)
    def target(p,idx):
        lane,spec=anchors[idx]
        return p[0][lane].target(spec)
    def cost(p,idx,spec):
        t,fc=target(p,idx)
        nominal,stress=sku.series_cost(adjust(t,*p[3],spec),p[1],p[2],fc)
        return float(nominal.sum()),float(stress.sum())
    folds=[prepare(o) for o in old.TRAIN_ORIGINS]
    original=np.array([[cost(p,j,BASE)[0] for j in range(len(anchors))] for p in folds])
    winner=0 if fast else int(original.mean(axis=0).argmin())
    assert abs(original[:,winner].mean()-4409.829116905606)<1e-6,"exact global champion drift"
    # Nested anchors are selected on earlier folds only, not the full CV champion.
    forward_anchors=list(FROZEN_FORWARD) if fast else [int(original[:i].mean(axis=0).argmin()) for i in range(3,8)]
    if fast:
        np.testing.assert_allclose([original[i,j] for i,j in zip(range(3,8),forward_anchors)],
            [4425.9171058549855,4505.5181977335815,3828.3122603250945,3734.182258986705,3735.338281313174],atol=1e-8,rtol=0)
    ids=list(dict.fromkeys([winner,*forward_anchors]))
    tables={j:np.array([[cost(p,j,s) for s in SPECS] for p in folds]) for j in ids}
    families={"fixed":np.array([s==BASE for s in SPECS]),"global":np.array([s[1]==0 and s[2]==1 for s in SPECS]),"adaptive":np.ones(len(SPECS),bool)}
    forward={}
    for name,allowed in families.items():
        rows=[]
        for i,j in zip(range(3,8),forward_anchors):
            a=choose(tables[j][:i,:,0],allowed)
            rows.append({"origin":old.TRAIN_ORIGINS[i],"anchor":anchors[j],"calibration":SPECS[a],"cost":float(tables[j][i,a,0])})
        forward[name]={"mean":float(np.mean([r["cost"] for r in rows])),"folds":rows}
    selected_family=min(families,key=lambda name:forward[name]["mean"])
    frozen={name:choose(tables[winner][:,:,0],a) for name,a in families.items()}
    frozen["forward_selected"]=frozen[selected_family]
    selection={"champion":anchors[winner],"candidate_count":len(anchors),"calibrations":len(SPECS),
               "nested_anchor_count":len(ids),"selected_family":selected_family,"forward":forward,
               "selected":{name:SPECS[j] for name,j in frozen.items()}}
    (out/"frozen.json").write_text(json.dumps(selection,indent=2))
    hold=[prepare(o) for o in old.HOLDOUT]
    p=prepare(157)
    t,fc=target(p,winner)
    d=ds.game_sales.T; opening=(ds.on_hand0,ds.pipe_w1,ds.pipe_w2)
    result={}
    for name,j in frozen.items():
        spec=SPECS[j];tg=adjust(t,*p[3],spec)
        q=orders_for(tg,fc,d,opening)
        for k in range(6):
            changed=d.copy();changed[k:]+=100
            np.testing.assert_array_equal(orders_for(tg,fc,changed,opening)[:k+1],q[:k+1])
        r=simulate(q,d,*opening)
        assert abs(independent_simulate(q,d,*opening)[3]-r.scored_cost)<1e-6
        assert np.allclose(r.weekly_total[:2],[380.6,533.2])
        result[name]={"spec":spec,"cv_cost":float(tables[winner][:,j,0].mean()),"cv_stress":float(tables[winner][:,j,1].mean()),
                      "holdout_cost":float(np.mean([cost(x,winner,spec)[0] for x in hold])),
                      "replay":r.scored_cost,"holding":r.scored_holding,"lost":r.lost_units_scored,"fill":r.fill_rate_scored,
                      "weekly":ledger(q,d,opening)}
    assert abs(result["fixed"]["replay"]-3631.8)<1e-6
    assert abs(result["fixed"]["holdout_cost"]-5336.122997542423)<1e-6
    stats={lane:cache.summary() for lane,cache in caches.items()}
    assert all(s["hits"]==11 and s["misses"]==0 and s["required"] for s in stats.values())
    report=selection|{"validity":"retrospective; historical windows previously exposed, nested forward selection uses only earlier folds","results":result,"cache":stats,
                      "mode":"frozen_anchor_repeat" if fast else "full_anchor_search",
                      "cv_evaluations":8*(len(anchors)+len(ids)*len(SPECS)),"elapsed_seconds":time.monotonic()-started}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print("VN2_AVAIL_TARGET_REPORT "+json.dumps(report),flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--forecast-cache",required=True)
    p.add_argument("--prior-cv")
    p.add_argument("--fast",action="store_true")
    p.add_argument("--out-dir",required=True)
    a=p.parse_args()
    if not a.fast and not a.prior_cv:
        p.error("--prior-cv required for full search")
    run(a.forecast_cache,a.prior_cv,a.out_dir,fast=a.fast)

"""Six-round inventory target schedules selected on chronological CV only."""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from . import policy_search as base
from . import ensemble_sweep as old
from . import hierarchical_research as h
from . import opus_research as op
from .batch_policy import scenario_arrays, score_scenarios
from .simulator import simulate, arrival_schedule
from .verify import independent_simulate
from .config import HOLDING_COST, SHORTAGE_COST

# Fixed before any scores are read. Two-week lead time: round 1 arrives week 3.
LEVELS = (.85, 1., 1.15)
ONES = (1.,)*6
ANCHORS = (
    ("causal-opus", ("o_anchor", *op.PUBLISHED_OPUS)),
    ("causal-opus", ("project","diverse",.4,.4,.55,1.4,3,1.1,1.125)),
    ("causal-opus", ("o_anchor", *op.BASELINE)),
    ("hierarchy", ("h_anchor", *h.BASELINE)),
)
PENALTIES = (0., 50., 200., 800.)

def schedules():
    return [ONES] + [s for s in itertools.product(LEVELS, repeat=6) if s != ONES]

def scale_target(target, schedule):
    s = np.asarray(schedule, float)
    target = np.asarray(target, float)
    if s.shape != (6,) or target.ndim != 2 or target.shape[0] != 6 or not np.isfinite(s).all() or np.any(s <= 0):
        raise ValueError("invalid six-round schedule")
    return target * s[:, None]

def orders_for(target, fc, demand, opening):
    oh,a0,a1 = [np.array(x, dtype=float, copy=True) for x in opening]
    q = []
    for t in range(6):
        stock = oh+a0+a1
        if fc is not None:
            stock = np.maximum(0,np.maximum(0,oh+a0-fc[t,:,0])+a1-fc[t,:,1])
        order = np.maximum(0,np.rint(target[t]-stock))
        q.append(order)
        oh = np.maximum(0,oh+a0-demand[t])
        a0,a1 = a1,order
    return np.stack(q)

def select(cost, specs, penalty, static=False):
    cost = np.asarray(cost,float)
    if cost.ndim != 2 or not len(cost) or cost.shape[1] != len(specs) or not np.isfinite(cost).all():
        raise ValueError("invalid historical scores")
    complexity = np.array([sum(abs(x-1.) for x in s) + sum(abs(a-b) for a,b in zip(s,s[1:])) for _,s in specs])
    objective = cost.mean(axis=0) + penalty*complexity
    if static:
        objective = np.where([s==ONES for _,s in specs],objective,np.inf)
    return int(np.argmin(objective))

def forward_select(cost,specs):
    if len(cost) != 8:
        raise ValueError("eight chronological folds required")
    rows=[]
    for p in PENALTIES:
        ids=[select(cost[:i],specs,p) for i in range(3,8)]
        rows.append({"penalty":p,"ids":ids,"fold_costs":[float(cost[i,j]) for i,j in zip(range(3,8),ids)]})
    static_ids=[select(cost[:i],specs,0.,static=True) for i in range(3,8)]
    static_costs=[float(cost[i,j]) for i,j in zip(range(3,8),static_ids)]
    for row in rows:
        row["mean_cost"]=float(np.mean(row["fold_costs"]))
    chosen=min(rows,key=lambda x:(x["mean_cost"],-x["penalty"]))
    # Retain a static fallback if weekly schedules do not improve forward folds.
    use_weekly=chosen["mean_cost"] < float(np.mean(static_costs))
    return {"penalty":chosen["penalty"],"use_weekly":use_weekly,"forward":rows,
            "static_forward_costs":static_costs,"static_forward_mean":float(np.mean(static_costs)),
            "selected":select(cost,specs,chosen["penalty"],static=not use_weekly)}

def ledger(q,demand,opening,sku_path=None):
    arrivals=arrival_schedule(q,opening[1],opening[2])
    oh=np.array(opening[0],float,copy=True)
    rows=[]
    sku=[]
    for t in range(8):
        avail=oh+arrivals[t]
        lost=np.maximum(0,demand[t]-avail)
        end=np.maximum(0,avail-demand[t])
        rows.append({"week":t+1,"scored":t>=2,"opening":float(oh.sum()),
                     "arrivals":float(arrivals[t].sum()),"orders":float(q[t].sum()) if t<6 else 0.,
                     "demand":float(demand[t].sum()),"ending":float(end.sum()),
                     "lost_units":float(lost.sum()),"holding_cost":float(HOLDING_COST*end.sum()),
                     "shortage_cost":float(SHORTAGE_COST*lost.sum()),
                     "fill":float(1-lost.sum()/demand[t].sum()) if demand[t].sum() else 1.})
        sku.append(np.stack([oh,arrivals[t],q[t] if t<6 else np.zeros_like(oh),demand[t],end,lost,HOLDING_COST*end,SHORTAGE_COST*lost]))
        oh=end
    if sku_path is not None:
        np.savez_compressed(sku_path,values=np.stack(sku),columns=np.array(["opening","arrivals","orders","demand","ending","lost_units","holding_cost","shortage_cost"]))
    return rows

def run(root,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    ds=old.load_dataset()
    _,baseline=old.run_organizer_benchmark(ds)
    assert abs(baseline.scored_cost-4334)<1e-6
    y=np.hstack([ds.history,ds.game_sales])
    c,woy,_=old.full_panel(ds)
    model=h.Hierarchy(c,woy,ds)
    lanes=("hierarchy","causal-opus")
    caches={lane:base.cache_for(lane,root,model,ds) for lane in lanes}
    specs=[(a,s) for a in range(len(ANCHORS)) for s in schedules()]
    def targets(origin):
        policies={lane:base.FoldPolicy(lane,base.load_fold(lane,caches[lane],model,ds,origin),model,origin) for lane in lanes}
        return [policies[lane].target(sp) for lane,sp in ANCHORS]
    def fold(origin, ids):
        ts=targets(origin)
        demand,opening=scenario_arrays(list(h.scenarios(y,c,origin)))
        rows=[]
        for j in ids:
            a,s=specs[j]
            target,fc=ts[a]
            rows.append(score_scenarios(scale_target(target,s),demand,opening,fc))
        return rows
    assert all(b-a>=8 for a,b in zip(old.TRAIN_ORIGINS,old.TRAIN_ORIGINS[1:]))
    assert old.TRAIN_ORIGINS[-1]+8<=old.HOLDOUT[0]
    cv=[]; fills=[]
    for i,origin in enumerate(old.TRAIN_ORIGINS):
        rows=fold(origin,range(len(specs)))
        cv.append([r["cost"] for r in rows]); fills.append([r["fill"] for r in rows])
        print("VN2_WEEKLY_PROGRESS",i+1,len(old.TRAIN_ORIGINS),flush=True)
    cv=np.asarray(cv); fills=np.asarray(fills)
    selection=forward_select(cv,specs)
    ids={"published_opus":specs.index((0,ONES)),
         "cv_opus":specs.index((1,ONES)),
         "incumbent":specs.index((2,ONES)),
         "static_cv":select(cv,specs,0.,static=True),
         "weekly_unrestricted_cv":select(cv,specs,0.),
         "forward_selected":selection["selected"]}
    frozen={"validity":"retrospective; historical windows previously exposed",
            "selection":selection,"anchors":ANCHORS,"specs":specs,"ids":ids,
            "objective":"mean historical nine-scenario cost; prior-fold-only forward selection"}
    (out/"frozen_selection.json").write_text(json.dumps(frozen,indent=2))
    np.savez_compressed(out/"cv_scores.npz",cost=cv,fill=fills,origins=old.TRAIN_ORIGINS)
    # No holdout or replay scoring until all configurations and selections freeze.
    hold=[fold(origin,list(ids.values())) for origin in old.HOLDOUT]
    ts=targets(157)
    demand=ds.game_sales.T
    opening=(ds.on_hand0,ds.pipe_w1,ds.pipe_w2)
    result=[]
    for k,(name,j) in enumerate(ids.items()):
        a,s=specs[j]
        target,fc=ts[a]
        target=scale_target(target,s)
        q=orders_for(target,fc,demand,opening)
        for t in range(6):
            changed=demand.copy(); changed[t:]+=100
            np.testing.assert_array_equal(orders_for(target,fc,changed,opening)[:t+1],q[:t+1])
        r=simulate(q,demand,*opening)
        assert abs(independent_simulate(q,demand,*opening)[3]-r.scored_cost)<1e-6
        weekly=ledger(q,demand,opening,out/f"{name}_sku_weeks.npz")
        assert abs(sum(w["holding_cost"]+w["shortage_cost"] for w in weekly[2:])-r.scored_cost)<1e-6
        assert np.allclose(r.weekly_total[:2],[380.6,533.2])
        result.append({"name":name,"anchor":a,"schedule":s,"cv_cost":float(cv[:,j].mean()),
                       "cv_fill":float(fills[:,j].mean()),"cv_fold_costs":cv[:,j].tolist(),
                       "holdout_cost":float(np.mean([x[k]["cost"] for x in hold])),
                       "holdout_fill":float(np.mean([x[k]["fill"] for x in hold])),
                       "replay_cost":r.scored_cost,"fill":r.fill_rate_scored,"weekly":weekly})
    by_name={r["name"]:r for r in result}
    assert abs(by_name["published_opus"]["replay_cost"]-3670)<1e-6
    assert abs(by_name["incumbent"]["replay_cost"]-3775.2)<1e-6
    stats={lane:cache.summary() for lane,cache in caches.items()}
    assert all(s["hits"]==11 and s["misses"]==0 and s["required"] for s in stats.values())
    report={"validity":frozen["validity"],"candidates":len(specs),"cv_evaluations":8*len(specs),
            "scenario_evaluations":72*len(specs),"selection":selection,"cache":stats,"results":result}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print("VN2_WEEKLY_REPORT "+json.dumps(report),flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--forecast-cache",required=True)
    p.add_argument("--out-dir",required=True)
    a=p.parse_args()
    run(a.forecast_cache,a.out_dir)

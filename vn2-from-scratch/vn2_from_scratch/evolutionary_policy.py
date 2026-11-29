"""Bounded differential evolution for the VN2 cost objective, with frozen CV selection."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
from . import ensemble_sweep as old
from . import hierarchical_research as h
from . import opus_research as op
from . import policy_search as base
from .batch_policy import scenario_arrays, score_scenarios
from .causal_cost_policy import causal_rollout
from .progress import Progress
from .simulator import simulate
from .verify import independent_simulate

PARAMETERS = ("ensemble_family", "lightgbm_share", "seasonal_share", "global_z",
              "projection_week_1", "projection_week_2") + tuple(
    f"{name}_{i+1}" for name,n in (("order_week_multiplier",6),
    ("level_multiplier",4),("level_z_offset",4),
    ("intermittent_multiplier",4),("level_unit_buffer",4)) for i in range(n))
BOUNDS = ((0.,1.),(0.,1.),(0.,.8),(-.8,1.5),(.6,1.4),(.6,1.4)) + (
    (.5,1.6),)*6 + ((.5,1.8),)*4 + ((-.8,.8),)*4 + ((.5,1.5),)*4 + ((-1.,2.),)*4
DEFAULT = np.array([1.,.5,.3,.2,1.,1.] + [1.]*6 + [1.2]*4 + [0.]*4 + [1.]*4 + [0.]*4)
SEED = 20261129

class ExpandedPolicy:
    def __init__(self,arrays,model,origin):
        self.outer={k:arrays["outer_"+k] for k in op.COMPONENT_KEYS}
        self.inner={k:arrays["inner_"+k] for k in op.COMPONENT_KEYS}
        self.actual=arrays["actual"]
        # Freeze segments at the fold origin, including only observable history.
        hist=model.c[:,max(0,origin-52):origin]
        level=old.mean(hist)
        self.segment=np.searchsorted(np.quantile(level,[.25,.5,.75]),level,side="right")
        count=np.isfinite(hist).sum(axis=1)
        zeros=np.sum(hist==0,axis=1)
        self.intermittent=np.divide(zeros,count,out=np.zeros(len(level)),where=count>0)>=.5

    def target(self,x):
        x=np.asarray(x,float)
        if x.shape!=(28,) or not np.isfinite(x).all():
            raise ValueError("invalid policy vector")
        family="diverse" if x[0]>=.5 else "pair"
        fc=np.maximum(0,op.blend(self.outer,family,x[1],x[2]))
        sigma=op.residual_sigma(self.actual,op.blend(self.inner,family,x[1],x[2]))[:,2]
        s=self.segment
        mean=fc[:,:,2]*x[6:12,None]*x[12:16][s]
        mean*=np.where(self.intermittent,x[20:24][s],1.)
        target=np.maximum(0,mean+(x[3]+x[16:20][s])*sigma+x[24:28][s])
        projection=fc.copy()
        projection[:,:,0]*=x[4]
        projection[:,:,1]*=x[5]
        return target,projection

    def orders(self,x,demand,opening):
        target,fc=self.target(x)
        def decide(t,oh,a0,a1,history):
            end1=np.maximum(0,oh+a0-fc[t,:,0])
            end2=np.maximum(0,end1+a1-fc[t,:,1])
            return np.maximum(0,np.rint(target[t]-end2))
        return causal_rollout(demand,opening,decide)

def optimize(objective,population=96,generations=30,seed=SEED):
    """Generational DE/rand/1/bin; every decision sees only the CV cost callback."""
    if not 4<=population<=256 or not 1<=generations<=100:
        raise ValueError("bounded population and generations required")
    rng=np.random.default_rng(seed)
    bounds=np.array(BOUNDS)
    lo,hi=bounds.T
    pop=rng.uniform(lo,hi,(population,len(lo)))
    pop[0]=DEFAULT
    costs=np.array([objective(x) for x in pop],float)
    if not np.isfinite(costs).all():
        raise ValueError("nonfinite objective")
    for generation in range(generations):
        prev=pop.copy()
        for i in range(population):
            a,b,c=rng.choice(np.delete(np.arange(population),i),3,replace=False)
            mutant=np.clip(prev[a]+.65*(prev[b]-prev[c]),lo,hi)
            cross=rng.random(len(lo))<.8
            cross[rng.integers(len(lo))]=True
            trial=np.where(cross,mutant,prev[i])
            cost=float(objective(trial))
            if not np.isfinite(cost):
                raise ValueError("nonfinite objective")
            if cost<costs[i]:
                pop[i],costs[i]=trial,cost
    idx=int(np.argmin(costs))
    return {"parameters":pop[idx].copy(),"cost":float(costs[idx]),
            "evaluations":population*(generations+1)}

def run(root,out,population=96,generations=30):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    ds=old.load_dataset()
    _,baseline=old.run_organizer_benchmark(ds)
    assert abs(baseline.scored_cost-4334)<1e-6
    y=np.hstack([ds.history,ds.game_sales])
    c,woy,_=old.full_panel(ds)
    model=h.Hierarchy(c,woy,ds)
    cache=base.cache_for("causal-opus",root,model,ds)
    origins=old.TRAIN_ORIGINS
    trials,fold_costs,fold_fills=[],[],[]
    anchors=[("o_anchor",*op.BASELINE),("o_anchor",*op.PUBLISHED_OPUS)]
    def fold(origin):
        arrays=base.load_fold("causal-opus",cache,model,ds,origin)
        return (ExpandedPolicy(arrays,model,origin),
                base.FoldPolicy("causal-opus",arrays,model,origin),
                *scenario_arrays(list(h.scenarios(y,c,origin))))
    with Progress(out/"progress.json") as p:
        start=time.monotonic()
        cv=[fold(o) for o in origins]
        total=population*(generations+1)
        def objective(x):
            rows=[score_scenarios(*args) for args in
                  ((target,demand,opening,fc) for policy,_,demand,opening in cv
                   for target,fc in [policy.target(x)])]
            trials.append(x.copy())
            fold_costs.append([r["cost"] for r in rows])
            fold_fills.append([r["fill"] for r in rows])
            if len(trials)%population==0:
                p.update("cv_evolution",len(trials),total,best_cost=float(np.min(np.mean(fold_costs,axis=1))))
                print("VN2_EVOLUTION_PROGRESS "+json.dumps(p.data),flush=True)
            return float(np.mean(fold_costs[-1]))
        best=optimize(objective,population,generations)
        x=best["parameters"]
        winner=next(i for i,v in enumerate(trials) if np.array_equal(x,v))
        assert abs(best["cost"]-float(np.min(np.mean(fold_costs,axis=1))))<1e-8
        records=[{"name":"evolved","parameters":dict(zip(PARAMETERS,x.tolist())),
                  "cv_cost":best["cost"],"cv_fill":float(np.mean(fold_fills[winner])),
                  "fold_costs":fold_costs[winner]}]
        for spec in anchors:
            rows=[policy.score(spec,demand,opening) for _,policy,demand,opening in cv]
            records.append({"name":spec[1],"spec":list(spec),
                            "cv_cost":float(np.mean([r["cost"] for r in rows])),
                            "cv_fill":float(np.mean([r["fill"] for r in rows])),
                            "fold_costs":[r["cost"] for r in rows]})
        selected=min(records,key=lambda r:r["cv_cost"])["name"]
        cv_seconds=time.monotonic()-start
        frozen={"objective":"mean historical CV official holding + lost-sale cost only",
                "selected_on":"eight CV folds only","selected":selected,"records":records}
        (out/"frozen_selection.json").write_text(json.dumps(frozen,indent=2))
        np.savez_compressed(out/"cv_scores.npz",parameters=np.asarray(trials),
                            names=np.asarray(PARAMETERS),origins=np.asarray(origins),
                            cost=np.asarray(fold_costs),fill=np.asarray(fold_fills))
        # Never load the holdout or replay forecasts before freezing.
        hold=[fold(o) for o in old.HOLDOUT]
        arrays=base.load_fold("causal-opus",cache,model,ds,157)
        evolved=ExpandedPolicy(arrays,model,157)
        anchor=base.FoldPolicy("causal-opus",arrays,model,157)
        demand=ds.game_sales.T
        opening=[ds.on_hand0,ds.pipe_w1,ds.pipe_w2]
        results=[]
        for i,rec in enumerate(records):
            if i==0:
                scores=[score_scenarios(t,d,o,f) for ep,_,d,o in hold for t,f in [ep.target(x)]]
                order=lambda d:evolved.orders(x,d,opening)
            else:
                spec=anchors[i-1]
                scores=[bp.score(spec,d,o) for _,bp,d,o in hold]
                order=lambda d:anchor.replay_orders(spec,d,opening)
            orders=order(demand)
            for t in range(6):
                changed=demand.copy()
                changed[t:]+=100
                np.testing.assert_array_equal(order(changed)[:t+1],orders[:t+1])
            result=simulate(orders,demand,*opening)
            assert abs(independent_simulate(orders,demand,*opening)[3]-result.scored_cost)<1e-6
            assert np.allclose(result.weekly_total[:2],[380.6,533.2])
            results.append(rec|{"holdout_cost":float(np.mean([r["cost"] for r in scores])),
                "holdout_fill":float(np.mean([r["fill"] for r in scores])),
                "replay_cost":result.scored_cost,"holding":result.scored_holding,
                "lost":result.lost_units_scored,"fill":result.fill_rate_scored})
        assert abs(results[1]["replay_cost"]-3775.2)<1e-6
        assert abs(results[2]["replay_cost"]-3670)<1e-6
        stats=cache.summary()
        assert stats["hits"]==11 and stats["misses"]==0 and stats["required"]
        report={"validity":"retrospective; historical windows previously exposed",
                "objective":frozen["objective"],"selected":selected,"parameters":28,
                "population":population,"generations":generations,"evaluations":best["evaluations"],
                "cv_evaluations":best["evaluations"]*len(origins),
                "scenario_evaluations":best["evaluations"]*len(origins)*9,
                "cv_seconds":cv_seconds,"cache":stats,"results":results}
        (out/"report.json").write_text(json.dumps(report,indent=2))
        p.update("complete",total,total)
        print("VN2_EVOLUTION_REPORT "+json.dumps(report),flush=True)
        return report

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--forecast-cache",required=True)
    parser.add_argument("--out-dir",required=True)
    parser.add_argument("--population",type=int,default=96)
    parser.add_argument("--generations",type=int,default=30)
    args=parser.parse_args()
    run(args.forecast_cache,args.out_dir,args.population,args.generations)

"""Large, deterministic policy-only VN2 search. No model fitting is permitted."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np

from . import ensemble_sweep as old
from . import hierarchical_research as h
from . import opus_research as op
from .batch_policy import scenario_arrays, score_scenarios
from .causal_cost_policy import causal_rollout
from .forecast_cache import ForecastCache, producer_digest
from .progress import Progress
from .simulator import simulate
from .verify import independent_simulate

BUDGET = 50_000
SEED = 20261022
MODELS = h.POINT_KEYS


def grid(lo, hi, n):
    return tuple(round(float(x), 6) for x in np.linspace(lo, hi, n))


def sample_grid(axes, count, rng):
    """Sample unique mixed-radix indices without materializing the full grid."""
    size = math.prod(len(axis) for axis in axes)
    if count > size:
        raise ValueError("policy budget exceeds grid")
    for idx in rng.choice(size, size=count, replace=False):
        items = []
        for axis in reversed(axes):
            idx, j = divmod(int(idx), len(axis))
            items.append(axis[j])
        yield tuple(reversed(items))


def candidates(lane, budget=BUDGET):
    if not 100 <= budget <= BUDGET:
        raise ValueError("budget must be 100..50000 per lane")
    rng = np.random.default_rng(SEED)
    slow = grid(.65, 1.25, 9)
    terminal = grid(.6, 1.2, 9)
    if lane == "hierarchy":
        anchors = [("h_anchor", *s) for s in h.SPECS]
        remaining = budget - len(anchors)
        point = sample_grid((("point",), MODELS, grid(.65,1.55,15),
                             grid(0,1.2,13), slow, terminal), remaining//2, rng)
        quantile = sample_grid((("quantile",), h.ALPHAS, grid(.2,1,13),
                                grid(0,1.2,13), slow, terminal),
                               remaining-remaining//2, rng)
        result = anchors + list(point) + list(quantile)
    elif lane == "causal-opus":
        anchors = [("o_anchor", *s) for s in op.SPECS]
        result = anchors + list(sample_grid((("project",), ("pair","diverse"),
                   grid(.1,.9,9), grid(0,.6,7), grid(.5,.9,9),
                   grid(.8,1.4,11), (1,2,3), slow, terminal),
                   budget-len(anchors), rng))
    else:
        raise ValueError("unknown lane")
    assert len(result) == budget and len(set(result)) == budget
    return result


def cache_for(lane, root, model, ds):
    if lane == "hierarchy":
        digest = producer_digest(old.Forecasts,old.mean,h.Hierarchy,h.pool_mean,
                                 h.calibration,h.monotone_quantiles,extra=h.ALPHAS)
        kind = "hierarchy"
    else:
        digest = producer_digest(old.Forecasts,old.mean,h.Hierarchy,h.pool_mean,
                                 op.fit_models,op.component_forecasts,
                                 op.prepare_components,extra=op.COMPONENT_KEYS)
        kind = "opus"
    return ForecastCache(root,kind,digest,model,ds,required=True)


def forbidden_fit():
    raise AssertionError("policy-only search must never fit a model")


def load_fold(lane, cache, model, ds, origin):
    n = model.n
    shape = (6,n,3)
    if lane == "hierarchy":
        schema = {k:(shape,False) for k in h.POINT_KEYS}
        schema.update(qs=(shape,False),factors=((6,),False))
    else:
        schema = {"incumbent":(shape,False),"actual":((24,n,3),True),
                  "bin_multiplier":((n,),False)}
        schema.update({"outer_"+k:(shape,False) for k in op.COMPONENT_KEYS})
        schema.update({"inner_"+k:((24,n,3),False) for k in op.COMPONENT_KEYS})
    return cache.get(origin,schema,forbidden_fit)


class FoldPolicy:
    def __init__(self,lane,arrays,model,origin):
        self.lane = lane
        self.arrays = arrays
        self.slow = np.stack([old.mean(model.c[:,max(0,t-52):t])<1.0
                              for t in range(origin,origin+6)])
        self.terminal = np.array([0,0,0,0,0.5,1.0])[:,None]
        self.blends = {}
        self.z = {}
        if lane == "hierarchy":
            self.points = {k:arrays[k] for k in MODELS}
            self.qs = arrays["qs"]
            self.leads = {k:v.sum(axis=2) for k,v in self.points.items()}
            self.roots = {k:np.sqrt(v) for k,v in self.leads.items()}
        else:
            self.outer = {k:arrays["outer_"+k] for k in op.COMPONENT_KEYS}
            self.inner = {k:arrays["inner_"+k] for k in op.COMPONENT_KEYS}
            self.inc = arrays["incumbent"].sum(axis=2)

    def adjust(self,target,slow,terminal):
        return np.maximum(0,target*np.where(self.slow,slow,1.)*
                          (1+(terminal-1)*self.terminal))

    def projection(self,family,share,seasonal,alpha,mult,horizon):
        key = (family,share,seasonal)
        if key not in self.blends:
            self.blends[key] = (op.blend(self.outer,*key),
                                op.residual_sigma(self.arrays["actual"],op.blend(self.inner,*key)))
        fc,sigma = self.blends[key]
        if alpha not in self.z:
            self.z[alpha] = NormalDist().inv_cdf(alpha)
        if mult == "opus_bins":
            mult = self.arrays["bin_multiplier"]
        return np.maximum(0,mult*(fc[:,:,2]+self.z[alpha]*sigma[:,horizon-1])),fc

    def target(self,spec):
        kind,*p = spec
        if kind == "h_anchor":
            return h.target(self.points,self.qs,tuple(p)),None
        if kind == "o_anchor":
            if tuple(p) == op.BASELINE:
                return 1.1*self.inc+.3*np.sqrt(self.inc),None
            return self.projection(*p)
        if kind == "point":
            name,cover,buf,slow,terminal = p
            target = cover*self.leads[name]+buf*self.roots[name]
            return self.adjust(target,slow,terminal),None
        if kind == "quantile":
            alpha,mix,buf,slow,terminal = p
            lead = self.leads["ensemble"]
            q = self.qs[:,:,h.ALPHAS.index(alpha)]
            target = (1-mix)*1.1*lead+mix*q+buf*self.roots["ensemble"]
            return self.adjust(target,slow,terminal),None
        if kind == "project":
            *base,slow,terminal = p
            target,fc = self.projection(*base)
            return self.adjust(target,slow,terminal),fc
        raise ValueError("unknown policy")

    def score(self,spec,demand,opening):
        target,fc = self.target(spec)
        return score_scenarios(target,demand,opening,fc)

    def replay_orders(self,spec,demand,opening):
        target,fc = self.target(spec)
        if fc is None:
            return old.rollout(target,demand,opening)[1]
        def decide(t,oh,a0,a1,history):
            end1=np.maximum(0,oh+a0-fc[t,:,0])
            end2=np.maximum(0,end1+a1-fc[t,:,1])
            return np.maximum(0,np.rint(target[t]-end2))
        return causal_rollout(demand,opening,decide)


def freeze(cost,fill,specs,lane):
    if cost.shape != fill.shape or cost.shape != (len(old.TRAIN_ORIGINS),len(specs)):
        raise ValueError("full CV coverage required before selection")
    if not np.isfinite(cost).all() or not np.isfinite(fill).all():
        raise ValueError("nonfinite CV scores")
    avg=cost.mean(axis=0)
    robust=avg+.45*cost.std(axis=0)+.15*(cost.max(axis=0)-avg)
    fills=fill.mean(axis=0)
    rank=np.argsort(robust,kind="stable")
    controls=([("h_anchor",*h.BASELINE)] if lane=="hierarchy" else
              [("o_anchor",*op.BASELINE),("o_anchor",*op.PUBLISHED_OPUS)])
    ids=[specs.index(s) for s in controls]+[int(rank[0]),int(np.argmax(fills))]
    feasible=rank[fills[rank]>=.95]
    if len(feasible):
        ids.append(int(feasible[0]))
    return list(dict.fromkeys(ids)),robust,fills,int(len(feasible))


def run(lane,root,out,budget=BUDGET,advanced=False):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    if advanced:
        from .advanced_policy import candidates as advanced_candidates, AdvancedFoldPolicy
        specs=advanced_candidates(lane)
        budget=len(specs)
        factory=AdvancedFoldPolicy
    else:
        specs=candidates(lane,budget)
        factory=FoldPolicy
    spec_json=[json.dumps(s,separators=(",",":")) for s in specs]
    spec_hash=hashlib.sha256("\n".join(spec_json).encode()).hexdigest()
    ds=old.load_dataset()
    _,anchor=old.run_organizer_benchmark(ds)
    assert abs(anchor.scored_cost-4334)<1e-6
    y=np.hstack([ds.history,ds.game_sales])
    c,woy,_=old.full_panel(ds)
    model=h.Hierarchy(c,woy,ds)
    cache=cache_for(lane,root,model,ds)
    origins=old.TRAIN_ORIGINS
    cost=np.empty((len(origins),budget))
    fill=np.empty_like(cost)
    timings=[]
    total=len(origins)*budget
    with Progress(out/"progress.json") as p:
        for i,origin in enumerate(origins):
            start=time.monotonic()
            arrays=load_fold(lane,cache,model,ds,origin)
            policy=factory(lane,arrays,model,origin)
            demand,opening=scenario_arrays(list(h.scenarios(y,c,origin)))
            best=float("inf")
            for j,spec in enumerate(specs):
                score=policy.score(spec,demand,opening)
                cost[i,j],fill[i,j]=score["cost"],score["fill"]
                best=min(best,score["cost"])
                if (j+1)%1000==0 or j+1==budget:
                    p.update("cv_policy_search",i*budget+j+1,total,origin=origin,
                             completed_folds=i,best_fold_cost=best,
                             policies_per_second=(j+1)/max(time.monotonic()-start,1e-9))
                    if j+1==1000 or (j+1)%10000==0 or j+1==budget:
                        print("VN2_POLICY_PROGRESS "+json.dumps(p.data),flush=True)
            timings.append(time.monotonic()-start)
        ids,robust,fills,feasible=freeze(cost,fill,specs,lane)
        if advanced:
            # Include each family\'s CV winner; no holdout/replay selection.
            for family in ('ss','adaptive','mpc','dp','rl'):
                group=[j for j,spec in enumerate(specs) if spec[0]==family]
                ids.append(min(group,key=lambda j:robust[j]))
            ids=list(dict.fromkeys(ids))
        def record(j):
            return {"id":j,"spec":list(specs[j]),"cv_robust":float(robust[j]),
                    "cv_cost":float(cost[:,j].mean()),"cv_fill":float(fills[j]),
                    "fold_costs":cost[:,j].tolist(),"fold_fills":fill[:,j].tolist()}
        frozen={"candidate_sha256":spec_hash,"selected_on":"eight CV folds only",
                "selected":[record(j) for j in ids],"cv_95pct_feasible":feasible}
        (out/"frozen_selection.json").write_text(json.dumps(frozen,indent=2))
        np.savez_compressed(out/"cv_scores.npz",specs=np.asarray(spec_json),
                            origins=np.asarray(origins),cost=cost,fill=fill)
        # No holdout or replay cache entry is read before selection is frozen.
        hold={j:[] for j in ids}
        for origin in old.HOLDOUT:
            policy=factory(lane,load_fold(lane,cache,model,ds,origin),model,origin)
            demand,opening=scenario_arrays(list(h.scenarios(y,c,origin)))
            for j in ids:
                hold[j].append(policy.score(specs[j],demand,opening))
        policy=factory(lane,load_fold(lane,cache,model,ds,157),model,157)
        demand=ds.game_sales.T
        opening=[ds.on_hand0,ds.pipe_w1,ds.pipe_w2]
        results=[]
        for j in ids:
            orders=policy.replay_orders(specs[j],demand,opening)
            for t in range(6):
                altered=demand.copy()
                altered[t:]+=100
                assert np.array_equal(policy.replay_orders(specs[j],altered,opening)[:t+1],
                                      orders[:t+1])
            r=simulate(orders,demand,*opening)
            assert abs(independent_simulate(orders,demand,*opening)[3]-r.scored_cost)<1e-6
            assert np.allclose(r.weekly_total[:2],[380.6,533.2])
            results.append(record(j)|{"holdout_cost":float(np.mean([x["cost"] for x in hold[j]])),
                            "holdout_fill":float(np.mean([x["fill"] for x in hold[j]])),
                            "replay_cost":r.scored_cost,"holding":r.scored_holding,
                            "lost":r.lost_units_scored,"fill":r.fill_rate_scored})
        assert abs(results[0]["replay_cost"]-3775.2)<1e-6
        if lane=="causal-opus":
            assert abs(results[1]["replay_cost"]-3670)<1e-6
        stats=cache.summary()
        assert stats["hits"]==11 and stats["misses"]==0 and stats["required"]
        report={"lane":lane,"advanced":advanced,"validity":"retrospective; historical windows previously exposed to earlier research",
                "candidates":budget,"cv_evaluations":total,"scenario_evaluations":total*9,
                "candidate_sha256":spec_hash,"cv_95pct_feasible":feasible,
                "cache":stats,"cv_fold_seconds":timings,"cv_seconds":sum(timings),
                "results":results}
        (out/"report.json").write_text(json.dumps(report,indent=2))
        p.update("complete",total,total,completed_folds=len(origins))
        print("VN2_POLICY_SEARCH_REPORT "+json.dumps(report),flush=True)
        return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--lane",choices=("hierarchy","causal-opus"),required=True)
    parser.add_argument("--forecast-cache",required=True)
    parser.add_argument("--out-dir",required=True)
    parser.add_argument("--budget",type=int,default=BUDGET)
    parser.add_argument("--advanced",action="store_true")
    args=parser.parse_args()
    run(args.lane,args.forecast_cache,args.out_dir,args.budget,args.advanced)

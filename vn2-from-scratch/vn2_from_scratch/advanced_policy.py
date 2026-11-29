"""Bounded advanced VN2 controllers on frozen forecasts.

MPC uses scenario lookahead; DP and Q-learning use a reduced, post-arrival
integer-stock MDP, not the full two-pipeline state. All decisions use only
current stock, committed arrivals, causal forecasts and synthetic demand.
"""
from functools import lru_cache
from statistics import NormalDist
import itertools
import numpy as np

from . import policy_search as base
from . import hierarchical_research as h
from . import opus_research as op
from .config import HOLDING_COST, SHORTAGE_COST
from .simulator import simulate

CAP = 24
DRAWS = 7
ACTION_SCALES = (0., .5, .8, 1., 1.25, 1.6, 2.)
LEVELS = np.array([.5, 1., 2., 4., 8.])
NORMALS = np.array([NormalDist().inv_cdf((i+.5)/DRAWS) for i in range(DRAWS)])
# Deterministic permutations of quantile paths, not realized future sales.
Z = np.stack([np.roll(NORMALS,k) for k in (0,2,4,1)],axis=1)


def candidates(lane):
    if lane=="hierarchy":
        anchors=[("h_anchor",*h.BASELINE)]
    elif lane=="causal-opus":
        anchors=[("o_anchor",*op.BASELINE),("o_anchor",*op.PUBLISHED_OPUS)]
    else:
        raise ValueError("invalid lane")
    return anchors + [("ss",*x) for x in itertools.product((.65,.85,1.),(.9,1.1,1.3),(.0,.4))] + [
        ("adaptive",*x) for x in itertools.product((.85,1.1,1.35),(.65,1.),(.0,.5),(.7,1.))] + [
        ("mpc",*x) for x in itertools.product((.5,1.),(0.,.5,1.),(.85,1.15))] + [
        ("dp",*x) for x in itertools.product((1,2,3),(.75,1.25))] + [
        ("rl",*x) for x in itertools.product((1,2,3),(.8,1.2))]


@lru_cache(maxsize=32)
def q_table(level_index,horizon,cap=CAP):
    """Fixed-seed tabular Q-learning on synthetic immediate-receipt demand.
    
    States are period and stock; actions select a top-up level. This is a
    deliberately small research approximation, not a trained demand model.
    """
    rng=np.random.default_rng(20261022+level_index*100+horizon)
    mean=float(LEVELS[level_index])
    q=np.zeros((horizon,cap+1,cap+1))
    visits=np.zeros_like(q)
    for episode in range(2500):
        stock=int(rng.integers(cap+1))
        for t in range(horizon):
            if rng.random()<max(.1,.8*(1-episode/2500)):
                action=int(rng.integers(cap+1))
            else:
                action=int(np.argmin(q[t,stock]))
            avail=max(stock,action)
            demand=int(rng.poisson(mean))
            next_stock=max(0,avail-demand)
            reward=HOLDING_COST*next_stock+SHORTAGE_COST*max(0,demand-avail)
            future=np.min(q[t+1,next_stock]) if t+1<horizon else 0.
            visits[t,stock,action]+=1
            q[t,stock,action]+=(reward+future-q[t,stock,action])/(visits[t,stock,action]**.6)
            stock=next_stock
    return np.argmin(q[0],axis=1)


def bellman_cost(samples,horizon,cap=CAP):
    """Expected cost after receipt for each available-stock level and SKU.
    
    Uniform discrete forecast scenarios. Future periods allow immediate
    replenishment in the reduced MDP; suffix-min is the Bellman minimization.
    """
    samples=np.asarray(samples,float)
    levels=np.arange(cap+1)[None,:,None]
    demand=samples.T[:,None,:]
    remaining=np.maximum(0,levels-demand)
    shortage=np.maximum(0,demand-levels)
    immediate=(HOLDING_COST*remaining+SHORTAGE_COST*shortage)
    next_state=np.rint(remaining).astype(int).clip(0,cap)
    value=np.zeros((samples.shape[1],cap+1))
    idx=np.arange(samples.shape[1])[:,None,None]
    for _ in range(horizon):
        cost=(immediate+value[idx,next_state]).mean(axis=2)
        value=np.minimum.accumulate(cost[:,::-1],axis=1)[:,::-1]
    return cost


class AdvancedFoldPolicy(base.FoldPolicy):
    def __init__(self,lane,arrays,model,origin):
        super().__init__(lane,arrays,model,origin)
        self.fc=(arrays["incumbent"] if lane=="hierarchy" else
                 op.blend(self.outer,"diverse",.9,.33800656001887974))
        self.fc=np.maximum(0,np.asarray(self.fc,float))
        if lane=="causal-opus":
            self.sigma=op.residual_sigma(arrays["actual"],
                op.blend(self.inner,"diverse",.9,.33800656001887974))
        else:
            # Empirical calibration based only on history before the fold.
            past=model.c[:,max(0,origin-52):origin]
            level=base.old.mean(past)
            sq=base.old.mean((past-level[:,None])**2)
            self.sigma=np.repeat(np.maximum(.5,np.sqrt(sq))[:,None],3,axis=1)
        level=[]
        intermittent=[]
        for t in range(origin,origin+6):
            past=model.c[:,max(0,t-52):t]
            level.append(base.old.mean(past))
            intermittent.append(base.old.mean(np.where(np.isfinite(past),past==0,np.nan)))
        self.level=np.stack(level)
        self.intermittent=np.stack(intermittent)
        self.draw_cache={}
        self.dp_cache={}

    def draws(self,t,spread):
        key=(t,spread)
        if key not in self.draw_cache:
            mu=np.column_stack([self.fc[t],self.fc[t,:,2]])
            sd=np.column_stack([self.sigma,self.sigma[:,2]])
            self.draw_cache[key]=np.maximum(0,mu[None,:,:]+spread*Z[:,None,:]*sd[None,:,:])
        return self.draw_cache[key]

    def decide(self,spec,t,oh,a0,a1):
        kind,*p=spec
        fc=self.fc[t]
        lead=fc.sum(axis=1)
        pos=oh+a0+a1
        if kind=="ss":
            trigger,cover,buf=p
            target=cover*lead+buf*np.sqrt(lead)
            return np.where(pos<=trigger*target,np.maximum(0,np.rint(target-pos)),0.)
        if kind=="adaptive":
            cover,slow,buf,terminal=p
            scale=np.where(self.intermittent[t]>=.35,slow,1.)
            scale*=1+(terminal-1)*self.terminal[t]
            target=cover*lead*scale+buf*self.sigma.sum(axis=1)
            return np.maximum(0,np.rint(target-pos))
        # Sample stock before the newly placed order arrives in t+2.
        if kind=="mpc":
            spread,future_weight,scale=p
        elif kind=="dp":
            horizon,scale=p
            spread=1.
        elif kind=="rl":
            horizon,scale=p
            spread=1.
        else:
            raise ValueError("unknown advanced policy")
        draws=self.draws(t,spread)
        # Input stock arrays have shape (observed scenarios, SKU).
        projected=np.maximum(0,oh[:,None,:]+a0[:,None,:]-draws[None,:,:,0])
        projected=np.maximum(0,projected+a1[:,None,:]-draws[None,:,:,1])
        center=np.maximum(0,scale*(fc[:,2]+.5*self.sigma[:,2])-projected.mean(axis=1))
        if kind=="rl":
            state=np.rint(projected.mean(axis=1)).astype(int).clip(0,CAP)
            level=np.argmin(abs(fc[:,2,None]-LEVELS[None,:]),axis=1)
            order=np.zeros_like(center)
            for i in range(len(LEVELS)):
                mask=level==i
                target=q_table(i,min(horizon,6-t))[state[:,mask]]
                order[:,mask]=np.maximum(0,np.rint(scale*target-state[:,mask]))
            return np.where(fc[:,2]<=8,order,np.rint(center))
        dp=None
        if kind=="dp":
            depth=min(horizon,6-t)
            key=(t,depth)
            if key not in self.dp_cache:
                self.dp_cache[key]=bellman_cost(draws[:,:,2],depth)
            dp=self.dp_cache[key]
        best=np.full_like(center,np.inf)
        chosen=np.zeros_like(center)
        for mult in ACTION_SCALES:
            q=np.maximum(0,np.rint(center*mult))
            avail=projected+q[:,None,:]
            end=np.maximum(0,avail-draws[None,:,:,2])
            loss=HOLDING_COST*end+SHORTAGE_COST*np.maximum(0,draws[None,:,:,2]-avail)
            if kind=="mpc" and t<5:
                # A bounded second scored period with no assumed future order.
                weight=future_weight
                loss+=weight*(HOLDING_COST*np.maximum(0,end-draws[None,:,:,3])+
                              SHORTAGE_COST*np.maximum(0,draws[None,:,:,3]-end))
            elif kind=="dp":
                state=np.rint(avail).astype(int).clip(0,CAP)
                # The reduced MDP is used only for low-volume, bounded stocks.
                reduced=dp[np.arange(avail.shape[-1])[None,None,:],state]
                use=(fc[:,2]<=6)[None,None,:] & (avail<=CAP)
                loss=np.where(use,reduced,loss)
            expected=loss.mean(axis=1)
            better=expected<best
            chosen=np.where(better,q,chosen)
            best=np.minimum(expected,best)
        return chosen

    def orders(self,spec,demand,opening):
        # Causal stock flow; never use demand[t] until the order is committed.
        if demand.ndim!=3:
            raise ValueError("expected week, scenario, SKU")
        oh,a0,a1=[np.array(x,copy=True,dtype=float) for x in opening]
        qs=[]
        for t in range(6):
            q=self.decide(spec,t,oh,a0,a1)
            if q.shape!=oh.shape or not np.isfinite(q).all() or np.any(q<0):
                raise ValueError("invalid advanced order")
            qs.append(q)
            oh=np.maximum(0,oh+a0-demand[t])
            a0,a1=a1,q
        return np.stack(qs)

    def score(self,spec,demand,opening):
        if spec[0] in ("h_anchor","o_anchor"):
            return super().score(spec,demand,opening)
        orders=self.orders(spec,demand,opening)
        runs=[simulate(orders[:,i],demand[:,i],*(a[i] for a in opening))
              for i in range(demand.shape[1])]
        return {"cost":float(np.mean([r.scored_cost for r in runs])),
                "fill":float(np.mean([r.fill_rate_scored for r in runs]))}

    def replay_orders(self,spec,demand,opening):
        if spec[0] in ("h_anchor","o_anchor"):
            return super().replay_orders(spec,demand,opening)
        return self.orders(spec,demand[:,None,:],
                           tuple(np.asarray(x)[None,:] for x in opening))[:,0,:]

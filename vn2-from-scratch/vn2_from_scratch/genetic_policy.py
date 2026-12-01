"""Bounded symbolic inventory policy evolution on cached causal forecasts.

Trees are data, never evaluated as Python code. A postfix stack interpreter
runs the same nonnegative integer-order rule on CPU or the optional CUDA path.
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
from numba import njit
from .config import HOLDING_COST, SHORTAGE_COST

# Features are in units of forecast demand (scale=max(1,f2)).
TERMINALS=("anchor","need83","need95","mean","stock","pipeline","last","remaining",
           "0","0.25","0.5","1","1.5","2","4")
OPS=("add","sub","mul","min","max","gate")
VALUES=(0.,.25,.5,1.,1.5,2.,4.)
MAX_NODES=31
MAX_DEPTH=4
POPULATION=64
GENERATIONS=6
SEED=20261201
DEV=(63,72,81,90)
CHECK=(99,108,117,126)

def nodes(tree):
    return 1 if isinstance(tree,str) else 1+nodes(tree[1])+nodes(tree[2])

def depth(tree):
    return 0 if isinstance(tree,str) else 1+max(depth(tree[1]),depth(tree[2]))

def encode(tree):
    if nodes(tree)>MAX_NODES or depth(tree)>MAX_DEPTH:
        raise ValueError("tree exceeds bound")
    code=[]
    def visit(t):
        if isinstance(t,str):code.append(TERMINALS.index(t))
        else:
            visit(t[1]);visit(t[2]);code.append(15+OPS.index(t[0]))
    visit(tree)
    return code

def pack(trees):
    out=np.full((len(trees),MAX_NODES),-1,dtype=np.int32)
    for i,t in enumerate(trees):
        c=encode(t);out[i,:len(c)]=c
    return out

@njit(cache=True)
def _cpu(codes,features,demand,opening):
    p=len(codes);s=demand.shape[1];m=demand.shape[2]
    orders=np.zeros((p,6,s,m),np.float64)
    held=np.zeros((p,s,m));lost=np.zeros((p,s,m))
    const=np.array((0.,.25,.5,1.,1.5,2.,4.))
    for j in range(p):
        for a in range(s):
            for b in range(m):
                oh,a0,a1=opening[0,a,b],opening[1,a,b],opening[2,a,b]
                prev=0.
                stack=np.empty(MAX_NODES,np.float64)
                for t in range(8):
                    q=0.
                    if t<6:
                        f0,f1,f2,target,q83,q95=features[t,b]
                        scale=max(1.,f2)
                        projected=max(0.,max(0.,oh+a0-f0)+a1-f1)
                        x=(max(0.,np.rint(target-projected))/scale,
                           max(0.,q83-projected)/scale,max(0.,q95-projected)/scale,
                           f2/scale,oh/scale,(a0+a1)/scale,prev/scale,(6.-t)/6.)
                        top=0
                        for z in codes[j]:
                            if z<0:break
                            if z<8:
                                stack[top]=x[z];top+=1
                            elif z<15:
                                stack[top]=const[z-8];top+=1
                            else:
                                r=stack[top-1];l=stack[top-2];top-=1
                                if z==15:v=l+r
                                elif z==16:v=l-r
                                elif z==17:v=l*r
                                elif z==18:v=min(l,r)
                                elif z==19:v=max(l,r)
                                else:v=r if l>0 else 0.
                                stack[top-1]=min(64.,max(-64.,v))
                        q=max(0.,np.rint(min(32.*scale+max(0.,target),stack[0]*scale)))
                        orders[j,t,a,b]=q
                    available=oh+a0
                    actual=demand[t,a,b]
                    oh=max(0.,available-actual)
                    if t>=2:
                        held[j,a,b]+=oh
                        lost[j,a,b]+=max(0.,actual-available)
                    a0=a1
                    if t<6:a1=q
                    prev=actual
    return orders,held,lost

CUDA_SOURCE=r"""
extern "C" __global__ void evaluate(
 const int* codes,const double* features,const double* demand,const double* opening,
 double* orders,double* held,double* lost,int policies,int scenarios,int skus) {
 int i=blockIdx.x*blockDim.x+threadIdx.x, cells=scenarios*skus;
 if(i>=policies*cells)return;
 int p=i/cells,c=i%cells,b=c%skus;
 double oh=opening[c],a0=opening[cells+c],a1=opening[2*cells+c],prev=0.,h=0.,l=0.;
 const double constants[7]={0.,.25,.5,1.,1.5,2.,4.};
 for(int t=0;t<8;t++){
  double q=0.;
  if(t<6){
   const double* f=features+(t*skus+b)*6;
   double scale=fmax(1.,f[2]), projected=fmax(0.,fmax(0.,oh+a0-f[0])+a1-f[1]);
   double x[8]={fmax(0.,rint(f[3]-projected))/scale,
      fmax(0.,f[4]-projected)/scale,fmax(0.,f[5]-projected)/scale,
      f[2]/scale,oh/scale,(a0+a1)/scale,prev/scale,(6.-t)/6.};
   double stack[31];int top=0;
   for(int k=0;k<31;k++){
    int z=codes[p*31+k];if(z<0)break;
    if(z<8)stack[top++]=x[z];
    else if(z<15)stack[top++]=constants[z-8];
    else{
     double r=stack[top-1],l=stack[top-2],v;top--;
     if(z==15)v=l+r;else if(z==16)v=l-r;else if(z==17)v=l*r;
     else if(z==18)v=fmin(l,r);else if(z==19)v=fmax(l,r);else v=l>0?r:0.;
     stack[top-1]=fmin(64.,fmax(-64.,v));
    }
   }
   q=fmax(0.,rint(fmin(32.*scale+fmax(0.,f[3]),stack[0]*scale)));
   orders[(p*6+t)*cells+c]=q;
  }
  double available=oh+a0,actual=demand[t*cells+c];
  oh=fmax(0.,available-actual);
  if(t>=2){h+=oh;l+=fmax(0.,actual-available);}
  a0=a1;if(t<6)a1=q;prev=actual;
 }
 held[i]=h;lost[i]=l;
}
"""

class GPU:
    """Optional existing native-CUDA helper; no CPU fallback disguised as GPU."""
    def __init__(self,helper):
        import sys
        import torch
        sys.path.insert(0,str(Path(helper).resolve(strict=True)))
        from native_cuda import NativeKernel
        if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
        torch.cuda.set_device(0)
        torch.ones(1,device="cuda:0",dtype=torch.float64)
        self.torch=torch
        self.kernel=NativeKernel(torch,source=CUDA_SOURCE)
    def __call__(self,codes,features,demand,opening):
        import ctypes as C
        from native_cuda import P,I,check
        torch=self.torch
        tensors=[torch.from_numpy(np.ascontiguousarray(x)).to("cuda:0") for x in (codes,features,demand,opening)]
        p,s,m=len(codes),demand.shape[1],demand.shape[2]
        q=torch.empty((p,6,s,m),device="cuda:0",dtype=torch.float64)
        h=torch.empty((p,s,m),device="cuda:0",dtype=torch.float64);l=torch.empty_like(h)
        args=[P(x.data_ptr()) for x in (*tensors,q,h,l)]+[I(p),I(s),I(m)]
        argv=(P*len(args))(*(C.cast(C.byref(a),P) for a in args))
        check(self.kernel.launch(self.kernel.kernel,(p*s*m+255)//256,1,1,256,1,1,0,
              P(torch.cuda.current_stream().cuda_stream),argv,None),"genetic inventory kernel")
        torch.cuda.synchronize()
        return tuple(x.cpu().numpy() for x in (q,h,l))

def evaluate(trees,fold,backend=_cpu,*,trace=False):
    f,d,o=fold
    f,d,o=(np.ascontiguousarray(x,dtype=np.float64) for x in (f,d,o))
    if f.shape!=(6,d.shape[2],6) or d.shape[0]!=8 or o.shape!=(3,*d.shape[1:]):
        raise ValueError("invalid input geometry")
    if any(not np.isfinite(x).all() for x in (f,d,o)) or any(np.any(x<0) for x in (f,d,o)):
        raise ValueError("nonfinite or negative inputs")
    q,h,l=backend(pack(trees),f,d,o)
    denom=d[2:].sum(axis=(0,2))
    H=h.sum(axis=2);L=l.sum(axis=2)
    result=np.stack(((HOLDING_COST*H+SHORTAGE_COST*L).mean(axis=1),
          (1-np.divide(L,denom[None,:],out=np.zeros_like(L),where=denom[None,:]>0)).mean(axis=1)),axis=1)
    if trace:return result,q
    return result

def random_tree(rng,limit=MAX_DEPTH):
    if limit==0 or rng.random()<.35:return TERMINALS[int(rng.integers(len(TERMINALS)))]
    return (OPS[int(rng.integers(len(OPS)))],random_tree(rng,limit-1),random_tree(rng,limit-1))

def paths(t):
    return [()] if isinstance(t,str) else [()]+[(i,)+p for i in (1,2) for p in paths(t[i])]

def get(t,p):
    return t if not p else get(t[p[0]],p[1:])

def replace(t,p,v):
    if not p:return v
    x=list(t);x[p[0]]=replace(t[p[0]],p[1:],v);return tuple(x)

def child(rng,a,b):
    pa=paths(a);pb=paths(b)
    p=pa[int(rng.integers(len(pa)))]
    v=random_tree(rng,2) if rng.random()<.5 else get(b,pb[int(rng.integers(len(pb)))])
    c=replace(a,p,v)
    return c if depth(c)<=MAX_DEPTH and nodes(c)<=MAX_NODES else a

SEEDS=("anchor","need83","need95",("mul","0.5",("add","anchor","need83")),
       ("max","anchor","need83"),("min","anchor","need83"))

def evolve(folds,backend=_cpu,*,penalty=0.,seed=SEED,population=POPULATION,generations=GENERATIONS):
    if not 8<=population<=256 or not 1<=generations<=40:raise ValueError("unbounded search")
    rng=np.random.default_rng(seed)
    pop=list(SEEDS);seen={}
    def refill():
        while len(pop)<population:
            t=random_tree(rng)
            if t not in pop:pop.append(t)
    refill()
    history=[]
    for generation in range(generations):
        new=[t for t in pop if t not in seen]
        for batch in (new[i:i+64] for i in range(0,len(new),64)):
            if not batch:continue
            a=np.stack([evaluate(batch,f,backend) for f in folds]).mean(axis=0)
            for t,row in zip(batch,a):seen[t]=(float(row[0]),float(row[1]))
        def fitness(t):
            c,f=seen[t]
            return c+penalty*max(0.,.95-f)+.15*nodes(t),repr(t)
        ranked=sorted(pop,key=fitness);best=ranked[0]
        history.append(dict(generation=generation+1,unique=len(seen),cost=seen[best][0],fill=seen[best][1]))
        if generation==generations-1:break
        pool=ranked[:max(8,population//4)]
        pop=ranked[:4]
        attempts=0
        while len(pop)<population and attempts<population*20:
            a,b=(pool[int(rng.integers(len(pool)))] for _ in range(2))
            t=child(rng,a,b);attempts+=1
            if t not in pop:pop.append(t)
        refill()
    champion=min(seen,key=fitness)
    return champion,seen[champion],history,len(seen)

def prepare(root):
    from . import policy_search as base, ensemble_sweep as old, hierarchical_research as h, stockout_risk as sr
    from .availability_target import FROZEN_ANCHORS,flags,adjust
    from .batch_policy import scenario_arrays
    from .multistage_risk import summarize
    ds=old.load_dataset();y=np.hstack([ds.history,ds.game_sales]);c,woy,_=old.full_panel(ds)
    model=h.Hierarchy(c,woy,ds);cache=base.cache_for("causal-opus",root,model,ds)
    folds=[];controls=[]
    _,anchor=FROZEN_ANCHORS[0]
    for origin in DEV+CHECK:
        arrays=base.load_fold("causal-opus",cache,model,ds,origin)
        policy=base.FoldPolicy("causal-opus",arrays,model,origin)
        d,o=scenario_arrays(list(h.scenarios(y,c,origin)));d=d[:,::3];o=tuple(a[::3] for a in o)
        target,fc=policy.target(anchor)
        forecast,pred=sr.forecast_components(arrays,anchor,"weights")
        residual=sr.residual_paths(arrays["actual"],pred)
        draw=np.stack([sr.sample_paths(x,residual,.6) for x in forecast])
        def quant(a):
            k=int(np.ceil(a*draw.shape[1]))-1
            return np.partition(draw[:,:,:,2],k,axis=1)[:,k]
        f=np.concatenate((forecast,target[:,:,None],quant(5/6)[:,:,None],quant(.95)[:,:,None]),axis=2)
        folds.append((f,d,np.stack(o)))
        fixed=sr.rollout(d,o,fc,target)[0]
        global95=sr.rollout(d,o,fc,adjust(target,*flags(c,origin),(.95,0.,1.)))[0]
        single=sr.rollout(d,o,forecast,target,draw,5/6,.5)[0]
        controls.append({k:summarize(q,d,o) for k,q in (("fixed",fixed),("global95",global95),("single_weights",single))})
    stat=cache.summary()
    assert stat["hits"]==8 and stat["misses"]==0 and stat["required"]
    return folds,controls,stat

def run(root,out,backend=_cpu):
    from .verify import independent_simulate
    started=time.monotonic();folds,controls,cache=prepare(root)
    if backend is not _cpu:
        for fold in folds[:4]:
            ref,refq=evaluate(SEEDS,fold,trace=True)
            actual,q=evaluate(SEEDS,fold,backend,trace=True)
            np.testing.assert_array_equal(q,refq)
            np.testing.assert_allclose(actual,ref,rtol=0,atol=1e-8)
    # Search sees only the first four folds. Later folds are scored after freeze.
    winners={};history={};unique={};train={}
    for name,p in (("cost",0.),("service",5000.)):
        t,metric,h,n=evolve(folds[:4],backend,penalty=p)
        winners[name]=t;history[name]=h;unique[name]=n;train[name]=metric
    trees=list(winners.values());results=[]
    for origin,fold,control in zip(DEV+CHECK,folds,controls):
        a,q=evaluate(trees,fold,backend,trace=True)
        if backend is not _cpu:
            ref,refq=evaluate(trees,fold,trace=True)
            np.testing.assert_array_equal(q,refq)
            np.testing.assert_allclose(a,ref,rtol=0,atol=1e-8)
        for j in range(len(trees)):
            f,d,o=fold
            ref=np.mean([independent_simulate(q[j,:,i],d[:,i],*o[:,i])[3] for i in range(d.shape[1])])
            assert abs(ref-a[j,0])<1e-6
        results.append({"origin":origin,"controls":control,"genetic":{k:{"cost":float(v[0]),"fill":float(v[1])} for k,v in zip(winners,a)}})
    report=dict(backend="cpu" if backend is _cpu else "cuda",winners=winners,history=history,
                unique_candidates=unique,train=train,folds=results,cache=cache,seed=SEED,
                population=POPULATION,generations=GENERATIONS,cuda_parity=(backend is not _cpu),seconds=time.monotonic()-started,
                validity="Four development then four previously explored chronological comparison folds; anchor 0 frozen; no reserved holdout/replay scoring. Service is a soft penalty, not a 95% guarantee.")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print("VN2_GENETIC_OK "+json.dumps(report),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--forecast-cache",required=True);p.add_argument("--out-dir",required=True)
    p.add_argument("--cuda-helper",help="Path to approved native_cuda.py directory")
    args=p.parse_args()
    run(args.forecast_cache,args.out_dir,GPU(args.cuda_helper) if args.cuda_helper else _cpu)

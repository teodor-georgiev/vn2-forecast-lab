"""Optional compiled equivalent of the bounded joint planning search."""
import numpy as np
from numba import njit
from .config import HOLDING_COST, SHORTAGE_COST

@njit(cache=True)
def _score(initial, draw, q, weight, penalty, i, j):
    total=0.
    for r in range(draw.shape[0]):
        stock=initial[i,r,j]
        v=0.
        for k in range(len(q)):
            net=stock+q[k]-draw[r,j,k+2]
            v+=weight**k*(HOLDING_COST*max(net,0.)+penalty*SHORTAGE_COST*max(-net,0.))
            stock=max(net,0.)
        total+=v
    return total/draw.shape[0]

@njit(cache=True)
def fused_joint(initial,draw,anchor,depth,weight,mix,penalty):
    n,r,m=initial.shape
    out=np.empty((depth,n,m));warm=np.empty((n,m));best=np.empty((n,m))
    rank=int(np.ceil((SHORTAGE_COST/(HOLDING_COST+SHORTAGE_COST))*r))-1
    for i in range(n):
        for j in range(m):
            stock=initial[i,:,j].copy()
            q=np.empty(depth)
            for k in range(depth):
                need=draw[:,j,k+2]-stock
                v=max(0.,np.rint(np.sort(need)[rank]))
                if k==0:v=max(0.,np.rint((1-mix)*anchor[i,j]+mix*v))
                q[k]=v
                stock=np.maximum(0.,stock+v-draw[:,j,k+2])
            value=_score(initial,draw,q,weight,penalty,i,j)
            warm[i,j]=value
            for sweep in range(2):
                for k in range(depth):
                    start=q[k];chosen=start
                    scale=draw[:,j,k+2].mean();step=max(1.,np.rint(.5*scale))
                    for v in (0.,start-step,start+step,start-1,start+1,np.rint(scale),np.rint(1.5*scale)):
                        trial=max(0.,np.rint(v))
                        if k==0:trial=max(0.,np.rint((1-mix)*start+mix*trial))
                        q[k]=trial
                        loss=_score(initial,draw,q,weight,penalty,i,j)
                        if loss<value-1e-10:
                            chosen=trial;value=loss
                    q[k]=chosen
            for k in range(depth):out[k,i,j]=q[k]
            best[i,j]=value
    return out,warm,best

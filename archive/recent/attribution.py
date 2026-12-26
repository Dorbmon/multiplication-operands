"""Differentiate an attention value with respect to individual convolution taps."""
import time,sys,base64
from unittest.mock import patch
import numpy as np
import torch
from runtime import Model,archive
from interchange import hooks
from inside import att_source,Captured
from inside_plan import transitions
from tap import ids,Taps,module
from attribution_plan import MIDPOINTS,rank,pick,sizes,sets
from route_parts import pack

class Measure:
    def __init__(self,s,taps):
        self.s=s
        self.site=taps.sites[0]
        self.blocks={i:q for i,q in taps.blocks.items()if i<self.site}
        self.offsets={i:taps.offsets[i]for i in self.blocks}
        self.width=max(hi for lo,hi in self.offsets.values())
        self.energy=taps.energy[:self.width]
        self.projections=taps.at_t
        self.mod=module(s)
        self.fn=self.mod.causal_conv1d_forward

    def conv(self,conv,h,cache,i,*args,**kw):
        assert cache is None and i in self.blocks
        old=self.fn(conv,h,cache,i,*args,**kw)
        self.seen.append(i)
        if self.mask is None:return old
        lo,hi=self.offsets[i]
        d=hi-lo
        base=h[:,-d:,-2].float()
        donor=self.projections[i].index_select(0,self.goals).float()
        lag=base+self.mask[:,lo:hi]*(donor-base)
        arg=h.clone()
        arg[:,-d:,-2]=lag.to(h.dtype)
        y=self.fn(conv,arg,cache,i,*args,**kw)
        z=old.clone()
        z[:,-d:,-1]=y[:,-d:,-1]
        return z

    def values(self,x,goals=None,mask=None):
        self.mask=mask
        self.goals=goals
        self.seen=[]
        result=[]
        att=self.s.layers[self.site].self_attn
        def save(m,a,h):
            result.append(h[:,-1].flatten(1).float())
            raise Captured
        with hooks()as add,patch.object(self.mod,'causal_conv1d_forward',self.conv):
            add(att_source(att),save)
            try:self.s.m.model(x,use_cache=False)
            except Captured:pass
        assert self.seen==list(self.blocks)
        return result[0]

    def batch(self,rows):
        x,y=zip(*rows)
        return ids(self.s,x),ids(self.s,y),torch.tensor([n//10-1 for n in y],device='cuda')

    def gradient(self,bs,rows=None):
        if rows is None:rows=transitions('dev')
        total=torch.zeros((MIDPOINTS,self.width),device='cuda',dtype=torch.float64)
        length=0.
        for j in range(0,len(rows),bs):
            x,y,goals=self.batch(rows[j:j+bs])
            with torch.no_grad():
                before=self.values(x)
                delta=self.values(y)-before
                length+=delta.double().square().sum()
            for k in range(MIDPOINTS):
                m=torch.full((1,self.width),(k+.5)/MIDPOINTS,device='cuda',requires_grad=True)
                altered=self.values(x,goals,m)
                objective=((altered-before)*delta).sum()
                g,=torch.autograd.grad(objective,m)
                assert torch.isfinite(g).all()
                total[k]+=g[0]
            print('gradient',j,float(total.mean(0).sum()/length),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        return (total/length).cpu().numpy()

    @torch.no_grad()
    def predict(self,rows,chosen,bs):
        mask=torch.zeros(len(chosen),self.width,device='cuda')
        for j,v in enumerate(chosen.values()):mask[j,v]=1.
        pieces=[]
        for j in range(0,len(rows),bs):
            chunk=rows[j:j+bs]
            x,y,goals=self.batch(chunk)
            w=len(chunk)
            n=len(mask)
            full=torch.cat([x,y,x.repeat(n,1)])
            src=torch.cat([goals,goals,goals.repeat(n)])
            zero=torch.zeros((2*w,self.width),device='cuda')
            gates=torch.cat([zero,mask.repeat_interleave(w,0)])
            p=self.values(full,src,gates).unflatten(0,(n+2,w)).transpose(0,1).contiguous()
            if 'null' in chosen:assert torch.equal(p[:,0],p[:,2+list(chosen).index('null')])
            pieces.append(p.cpu().numpy())
            if j%(bs*10)==0:print('activation',j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        return np.concatenate(pieces)

def errors(x):
    q=x.astype(np.float64)
    return np.sum((q[:,2:]-q[:,1:2])**2,(0,2))/np.square(q[:,1]-q[:,0]).sum()

def main(key,grad_bs,bs,pilot=False):
    assert key=='q35s'
    s=Model(key)
    with torch.no_grad():t=Taps(s)
    exp=Measure(s,t)
    grads=exp.gradient(grad_bs)
    if pilot:return
    score=grads.mean(0)
    limits=sizes(exp.width)
    order=rank(score)
    prefix={str(n):order[:n] for n in limits}
    curve=exp.predict(transitions('dev'),prefix,bs)
    loss=errors(curve)
    n=limits[pick(loss)]
    print('dev',loss,'chosen',n,flush=True)
    selection=sets(score,exp.energy,exp.offsets,n)
    out=dict(meta=s.meta(),gradient_batch=grad_bs,bs=bs,site=exp.site,offsets=exp.offsets,gradient=grads.tolist(),
           width=exp.width,energy=exp.energy.tolist(),labels=list(selection),grid=limits,chosen=n,
           dev_curve=pack(curve),masks={k:v.tolist()for k,v in selection.items()})
    for label in ['dev','test']:
        z=exp.predict(transitions(label),selection,bs)
        print(label,errors(z),flush=True)
        out[label]=dict(packed=pack(z),shape=list(z.shape),rows=transitions(label))
    archive(key+'_attribution',out)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

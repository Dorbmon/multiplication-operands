"""Change only the T to U convolution edge while the rest of the network is live."""
from unittest.mock import patch
import time,sys
import torch
from short_sequence import followup_model
from runtime import archive
from interchange import hooks
from fixed_input import decode, source
from fixed_plan import grid
from batches import Resume
from tap import Taps,module
from tap_plan import natural,choices,foil

class Experiment:
    def __init__(self,s,taps):
        self.s=s
        self.t=taps
        self.i,self.j=taps.sites
        self.labels=natural()
        self.k={k:j for j,k in enumerate(self.labels)}
        self.u=s.r-2
        self.toT=['T','TU','withT']
        self.toU=['stop','through','U','TU']
    def group(self,x):return x.unflatten(0,(len(self.labels),self.n))
    def conv(self,conv,h,cache,i,*args,**kw):
        assert cache is None and i!=self.i and i!=self.j
        self.seen.append(i)
        old=self.fn(conv,h,cache,i,*args,**kw)
        u=self.u
        a=self.s.layers[i].linear_attn
        d=a.value_dim
        changed=h.clone()
        z=self.group(changed)[:,:,:,u-1]
        v=z[:,:,-d:]
        k=self.k
        if i<self.j:
            assert self.t.index[conv]==i
            lo,hi=self.t.offsets[i]
            v[k['reverse']]=v[0]
            for tag in ['stop','through','withT','early'if i<self.i else 'middle']:
                v[k[tag]]=v[1]
            z[k['qk'],:,:-d]=z[1,:,:-d]
            v[k['full']:]=torch.where(self.t.mask[1:,None,lo:hi],v[1:2],v[:1])
        else:
            v[k['late']]=v[1]
        new=self.fn(conv,changed,cache,i,*args,**kw)
        result=old.clone()
        result[:,:,u]=new[:,:,u]
        # The two references have never been touched.
        assert torch.equal(result[:2*self.n],old[:2*self.n])
        return result
    def values(self,m,a,h):
        z=self.group(h.clone())
        u=self.u
        for name in self.toT:
            z[self.k[name],:,u-1]=z[1,:,u-1]
        for name,src in zip(self.toU,['base','full','target','target']):
            z[self.k[name],:,u]=z[self.k[src],:,u]
        return z.flatten(0,1)
    def output(self,m,args):
        z=self.group(args[0].clone())
        e=self.s.e
        for name in set(self.toU+self.toT):
            src='full' if name in ['stop','withT'] else 'base'
            z[self.k[name],:,:e]=z[self.k[src],:,:e]
        return (z.flatten(0,1),)
    def run(self,part):
        self.n=len(part)
        s=self.s
        alt=[(foil(n//10)*10+n%10,b)for n,b in part]
        ids=s.batch(part).repeat(len(self.labels),1)
        y=self.group(ids)
        y[1]=s.batch(alt)
        y[self.k['reverse']]=y[1]
        assert torch.equal(y[0,:,self.u:],y[1,:,self.u:])
        assert (y[0,:,self.u-1]!=y[1,:,self.u-1]).all()
        mod=module(s)
        self.fn=mod.causal_conv1d_forward
        self.seen=[]
        with hooks()as add,patch.object(mod,'causal_conv1d_forward',self.conv):
            for i in self.t.sites:
                att=s.layers[i].self_attn
                add(source(att),self.values)
                add(att.o_proj,self.output,pre=True)
            out=self.group(decode(s,ids))
        assert self.seen==4*[i for i,l in enumerate(s.layers) if hasattr(l,'linear_attn')]
        assert torch.equal(out[0],out[2])
        return {k:out[j].tolist()for k,j in self.k.items()}

@torch.inference_mode()
def main(key,bs):
    s=followup_model(key)
    taps=Taps(s)
    exp=Experiment(s,taps)
    rows=grid()
    o=dict(meta=s.meta(),bs=bs,rows=rows,sites=taps.sites,offsets=taps.offsets,energy=taps.energy.tolist(),
          sets={k:v.tolist()for k,v in taps.sets.items()},ids={})
    stage=Resume(key+'_tap_natural',o,['tap','tap_natural','tap_plan','fixed_input','fixed_plan'])
    for j in range(0,len(rows),bs):
        part=rows[j:j+bs]
        one=part+[part[0]]*(bs-len(part))
        y=stage(j,lambda:exp.run(one))
        for k,v in y.items():o['ids'].setdefault(k,[]).extend(v[:len(part)])
        if j%(bs*5)==0:print(key,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(key+'_tap_natural',o)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))

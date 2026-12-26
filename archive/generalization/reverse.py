"""Disaggregate the reversed multiplicand's sources with native convolution and decoding."""
from unittest.mock import patch
import hashlib,sys,time,json,gzip
import torch
from panel_shift import ROOT,DATA,PREFIX,encode
from reverse_plan import rows,design,SOFT,STATE,QK,LAG1,REST,SITES
from interchange import hooks
from runtime import Model
from batches import Resume

class Paths:
    def __init__(self,s):
        self.s=s
        self.r=len(s.encode(PREFIX))
        self.e=self.r+4
        self.sites=SITES
        self.plans=design()
        self.labels=['clean','target',*self.plans]
        self.count=len(self.labels)
        self.fields={c:self.r+i for i,c in enumerate('SOTU')}
        m=sys.modules[type(s.layers[0].linear_attn).__module__]
        self.mod=m
        self.f=m.causal_conv1d_forward
        self.recurrent={i:l.linear_attn for i,l in enumerate(s.layers)if hasattr(l,'linear_attn')}
        assert all(l.conv1d.kernel_size==(4,) and l.conv1d.dilation==(1,)for l in self.recurrent.values())
        assert set(self.recurrent)=={i for i in range(24)if i%4!=3}
        self.assign={}
        self.alternate={}
        self.restore={}
        for i in range(24):
            masks=[0,31]+[v['mask'][i]for v in self.plans.values()]
            state=STATE if i in self.recurrent else SOFT
            self.assign[i]=torch.tensor([int(bool(m&state))for m in masks],device='cuda')
            self.alternate[i]={flag:[j for j,m in enumerate(masks) if bool(m&state)!=bool(m&flag)]
                               for flag in (QK,LAG1,REST)}
            self.restore[i]=[(k,v['swap'][str(i)])for k,v in enumerate(self.plans.values(),2)if str(i)in v['swap']]
        self.clamps={k:[j for j,spec in enumerate(self.plans.values(),2)if spec['clamp'].get(k[0])==k[1]]
                     for k in [(f,d)for f in 'OTU'for d in (0,1)]}
    def group(self,x):return x.unflatten(0,(self.count,self.n))
    def set_inputs(self,args,i):
        x=self.group(args[0].clone())
        # S is the leftmost token of this equation. Earlier tokens are
        # identical, so either reference defines its full local response.
        x[:,:,self.r]=x[:,:,self.r].index_select(0,self.assign[i])
        for (pos,source),ix in self.clamps.items():
            if ix:x[ix,:,self.fields[pos]]=x[source,:,self.fields[pos]]
        return (x.flatten(0,1),*args[1:])
    def conv(self,conv,h,cache,i,*args,**kw):
        assert cache is None and conv is self.recurrent[i].conv1d
        v=self.recurrent[i].value_dim
        old=self.group(self.f(conv,h,cache,i,*args,**kw))
        z=h.clone()
        x=self.group(z)
        x[:,:,:,self.r]=x[:,:,:,self.r].index_select(0,1-self.assign[i])
        other=self.group(self.f(conv,z,cache,i,*args,**kw))
        # Keep the state update at S intact. For each of its three later
        # neighbors, selectively give the convolution the other input.
        a=self.alternate[i]
        r=self.r
        y=old.clone()
        y[a[QK],:,:-v,r+1:r+4]=other[a[QK],:,:-v,r+1:r+4]
        y[a[LAG1],:,-v:,r+1]=other[a[LAG1],:,-v:,r+1]
        y[a[REST],:,-v:,r+2:r+4]=other[a[REST],:,-v:,r+2:r+4]
        return y.flatten(0,1)
    def value(self,h,i):
        x=self.group(h.clone())
        for j,positions in self.restore[i]:
            for name in positions:x[j,:,self.fields[name]]=x[1,:,self.fields[name]]
        return x.flatten(0,1)
    def output(self,a,i):
        x=self.group(a[0].clone())
        for j,_ in self.restore[i]:x[j,:,:self.e]=x[0,:,:self.e]
        return (x.flatten(0,1),)
    def run(self,part):
        self.n=len(part)
        x=torch.tensor([o['start']for o in part],device='cuda').repeat(self.count,1)
        self.group(x)[1]=torch.tensor([o['target']for o in part],device='cuda')
        assert x.shape[1]==self.e+1 and all(o['pos']==self.r for o in part)
        with hooks()as add,patch.object(self.mod,'causal_conv1d_forward',self.conv):
            for i,l in enumerate(self.s.layers):
                add(l,lambda m,a,i=i:self.set_inputs(a,i),pre=True)
                if i in self.sites:
                    add(l.self_attn.v_proj,lambda m,a,h,i=i:self.value(h,i))
                    add(l.self_attn.o_proj,lambda m,a,i=i:self.output(a,i),pre=True)
            for _ in range(4):
                y=self.s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1)
                x=torch.cat([x,y[:,None]],1)
        u=self.group(x)[:,:,self.e+1:]
        assert torch.equal(u[0],u[2]) and torch.equal(u[1],u[33])
        return {k:v.tolist()for k,v in zip(self.labels,u)}

@torch.inference_mode()
def main(bs,pilot=False):
    key='q35s'
    s=Model(key)
    x=Paths(s)
    src=hashlib.sha256()
    for name in ['reverse','reverse_plan','panel_shift']:
        src.update((ROOT/(name+'.py')).read_bytes())
    for phase in ('test','screen'):
        writes=DATA/('reverse_'+phase+'.json.gz')
        if writes.exists():continue
        pairs=rows(phase)
        tokens=encode(key,'reverse',pairs,s.bos,s.encode)
        out=dict(meta=dict(s.meta(),prefix=PREFIX),bs=bs,phase=phase,rows=pairs,plans=x.plans,tokens=tokens,ids={})
        resume=Resume('reverse_'+phase,dict(out,source=src.hexdigest()),[])
        for j in range(0,len(pairs),bs):
            part=tokens[j:j+bs]
            expanded=part+[part[0]]*(bs-len(part))
            res=resume(j,lambda:x.run(expanded))
            for k,v in res.items():out['ids'].setdefault(k,[]).extend(v[:len(part)])
            if j%(bs*5)==0:print(phase,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            if pilot:return
        tmp=writes.with_suffix('.part')
        tmp.write_bytes(gzip.compress(json.dumps(out,separators=(',',':'),allow_nan=False).encode(),mtime=0))
        tmp.replace(writes)
if __name__=='__main__':main(int(sys.argv[1]),'pilot'in sys.argv)

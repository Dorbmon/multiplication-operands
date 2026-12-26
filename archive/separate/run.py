"""Causal test of operand tables in two dense MLPs and one Qwen4 expert."""
import sys,time,hashlib,json,gzip
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from layout import ROOT,DATA,PREFIXES,LAYERS,panels,prompts,locations,label
from table_math import Terms
from runtime import Model
from repeat import set_prefix
from exchange_terms import Exchange
from batches import Resume

def digest():
    h=hashlib.sha256()
    for directory,names in [('separate',['layout','run','table_math']),('expert',['plan','tower']),
                             ('recent',['exchange_terms','repeat','consensus','matched'])]:
        for q in names:h.update((ROOT.parent/directory/(q+'.py')).read_bytes())
    return h.hexdigest()

def save(key,data):
    p=DATA/(key+'.json.gz')
    tmp=p.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    tmp.replace(p)

def extend(result,q):
    for k,v in q.items():
        for name,values in v.items():
            result.setdefault(k,{}).setdefault(name,[]).extend(values)

class Dense:
    def __init__(self,s,bs,level,prefix):
        set_prefix(s,prefix)
        rows=[[(n,b,n,b)]for n,b in prompts()]
        t=self.t=Exchange(s,level,bs,rows)
        assert prompts()==t.vocab
        self.bs=bs
        h=t.bank
        self.terms=Terms(h['g'],h['v'],h['y'],lambda x:F.linear(x,t.weights))
        self.obs=dict(native=h['tokens'].tolist())
    def sample(self,method,part):
        t=self.t
        n=len(part)
        x=torch.as_tensor(part,device='cuda')
        x=torch.cat([x,x[:1].expand(self.bs-n,*x.shape[1:])])
        i,writes,quality=getattr(self.terms,method)(x)
        store=dict(ids={},scores={},angles={k:q[:n].tolist()for k,q in quality.items()})
        h=t.bank
        for name,proposed in writes.items():
            z=h['hidden'][i]
            z[:,-1]=h['x'][i]+proposed.bfloat16()
            if name=='same':assert torch.equal(z,h['hidden'][i])
            for j in range(t.i+1,len(t.s.layers)):
                z=t.s.layers[j](z,**t.kw[j])
            v=t.s.m.lm_head(t.norm(z)[:,-1].contiguous())
            pred=v.argmax(-1)
            if name=='same':assert torch.equal(pred,h['tokens'][i])
            store['ids'][name]=pred[:n].tolist()
            store['scores'][name]=v[:n,t.s.digits].float().tolist()
        return store
    def run(self,method,loc,stage):
        out={}
        for start in range(0,len(loc),self.bs):
            part=loc[start:start+self.bs]
            v=stage(start,lambda:self.sample(method,part))
            extend(out,v)
            if start%(4*self.bs)==0:
                print(method,start,len(loc),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        return out

class Routed:
    def __init__(self,s,bs,level,prefix):
        import tower
        assert level==32
        with patch.object(tower,'grid',prompts):
            t=self.t=tower.Tower(s,bs,prefix,12)
        self.bs=bs
        b=t.b
        self.obs={k:t.obs[k]for k in ['native','digits','index','weight']}
        # Same float32 SiLU as the previous three-corner calculation.
        g=t.array('g0').astype('f')
        act=g/(1.+np.exp(-g))
        self.terms=Terms(torch.as_tensor(act),b['u0'].cpu(),b['z'].cpu(),lambda x:x)
    def run(self,method,loc,stage):
        i,writes,quality=getattr(self.terms,method)(torch.as_tensor(loc))
        proposed={k:v.numpy()for k,v in writes.items()}
        y=self.t.answer(i.numpy(),proposed,stage)
        y['angles']={k:q.tolist()for k,q in quality.items()}
        return y

@torch.inference_mode()
def main(key,bs,tags):
    torch.set_float32_matmul_precision('highest')
    s=Model(key)
    if key!='q4':assert all(next(l.parameters()).is_cuda for l in s.layers)
    cls=Routed if key=='q4'else Dense
    a,b=panels()
    for tag in tags or list(PREFIXES):
        pilot=tag=='pilot'
        prefix=PREFIXES['original'if pilot else tag]
        for level in LAYERS[key]:
            runner=cls(s,bs,level,prefix)
            output=dict(meta=s.meta(),site=level,bs=bs,obs=runner.obs,grid=prompts(),
                  rectangles=a.tolist(),paired=b.tolist())
            hdr=dict(output,sha=digest())
            name=label(key,level,tag)
            for method,loc in [('exchange',locations(b)),('forward',locations(a)),('verify',locations(a))]:
                stage=Resume('separate_'+name+'_'+method,hdr,['exchange_terms','repeat'])
                print(name,method,time.ctime(),flush=True)
                output[method]=runner.run(method,loc[:bs+1]if pilot else loc,stage)
            if not pilot:save(name,output)
            del runner
            if pilot:print('pilot passed',flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3:])

"""Factor five inputs independently while holding the two new values fixed."""
import gzip
import hashlib
import json
import sys
import time

import torch

from two_reads_plan import ROOT,DATA,BITS,SITES,cases,plan,repeat,selector
from interchange import Model,hooks
from batches import Resume


class Pair:
    def __init__(self,bs):
        self.s=s=Model('q4')
        self.bs=bs
        self.r,self.e=s.r+1,s.e+1
        assert len(s.layers)==40 and not s.bos and s.c.indexer_budget>self.e+5
        assert all(s.layers[i].ple is None for i in range(27,40))
        self.tasks=plan()
        self.names=list(self.tasks)
        self.sources=torch.tensor(list(self.tasks.values()),device='cuda')
        self.switch=[j for j,x in enumerate(self.tasks.values()) if x[-1]]
        self.ref=[j for j,k in enumerate(self.names) if k.startswith('ref')]
        self.clean=self.sources[self.ref,0]
        self.duplicate=[torch.tensor([self.names.index(d) for d in lst],device='cuda')
                        for lst in (repeat().keys(),repeat().values())]

    def view(self,x):return x.unflatten(0,(len(self.names),self.bs))

    def choose(self,i,args):
        x=self.view(args[0].clone())
        j=self.sources[self.switch,selector(i)]
        x[self.switch,:,self.r]=x[j,:,self.r]
        return (x.flatten(0,1),*args[1:])

    def value(self,i,y):
        v=self.view(y.clone())
        v[:,:,self.r]=v[:4,:,self.r].index_select(0,self.sources[:,5+SITES.index(i)])
        return v.flatten(0,1)

    def fix(self,args):
        h=self.view(args[0].clone())
        h[self.ref,:,:self.e]=h[self.clean,:,:self.e]
        return (h.flatten(0,1),)

    def batch(self,rows):
        n=len(rows)
        padded=rows+rows[-1:]*(self.bs-n)
        s=self.s
        def prompt(a,b):
            ids=s.encode(s.prefix+f'{a}*{b}=')
            assert ids==s.encode(s.prefix)+[s.digits[int(z)] for z in str(a)]+s.encode('*')+[s.digits[b]]+s.encode('=')
            assert len(ids)==self.e+1
            return ids
        q=torch.tensor([[prompt(a,b if b else d) for a,d in padded] for b in [1,2,3,0]],device='cuda')
        x=q.index_select(0,self.sources[:,0]).flatten(0,1)
        before,after=self.duplicate
        saved=[]
        with hooks() as put:
            for i in range(27,40):
                put(s.layers[i],lambda m,a,i=i:self.choose(i,a),pre=True)
                if i in SITES:
                    att=s.layers[i].self_attn
                    assert not hasattr(att,'v_norm')
                    put(att.v_proj,lambda m,a,h,i=i:self.value(i,h))
                    put(att.o_proj,lambda m,a:self.fix(a),pre=True)
            for t in range(5):
                logits=s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1]
                ids=self.view(logits.argmax(-1))
                z=self.view(logits[:,s.digits+s.nl].float())
                assert torch.isfinite(z).all()
                assert torch.equal(ids[before],ids[after]) and torch.equal(z[before],z[after]),t
                saved.append(z[:,:n].tolist())
                x=torch.cat((x,ids.flatten()[:,None]),1)
        return dict(ids=self.view(x)[:,:n,-5:].tolist(),scores=saved)


@torch.inference_mode()
def main(bs=2,pilot=False):
    torch.set_float32_matmul_precision('highest')
    exp=Pair(bs)
    raw=dict(meta=exp.s.meta(),bs=bs,plan=plan(),bits=BITS,rows=cases())
    h=hashlib.sha256()
    for f in ('two_reads','two_reads_plan','identity_plan','across_plan'):
        h.update((ROOT/(f+'.py')).read_bytes())
    cache=Resume('q4_two_reads',dict(source=h.hexdigest(),**raw),[])
    raw['parts']=[]
    for j in range(0,len(raw['rows']),bs):
        part=raw['rows'][j:j+bs]
        raw['parts'].append(exp.batch(part) if pilot else cache(j,lambda:exp.batch(part)))
        print('q4 two reads',j,len(raw['rows']),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if pilot: return
    file=DATA/'q4_two_reads.json.gz'
    tmp=file.with_suffix('.part')
    tmp.write_bytes(gzip.compress(json.dumps(raw,allow_nan=False).encode(),compresslevel=4,mtime=0))
    tmp.replace(file)


if __name__=='__main__':main(int(sys.argv[1]))

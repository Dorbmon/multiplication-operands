"""Reselect the two sources only at the current query in live greedy generation."""
import time,sys,base64
from contextlib import contextmanager
import numpy as np
import torch
from protocol import ROOT,FOLDS,facts,select,SITE,RANK
from train import tagged,read,save

@contextmanager
def hook(layer,fn):
    handle=layer.register_forward_pre_hook(fn)
    try:yield
    finally:handle.remove()

def network(key):
    if key=='q25':
        sys.path.insert(0,str(ROOT.parent/'circuit'))
        from engine import Model,metadata
        s=Model()
        return s,s.encode,metadata()
    sys.path.insert(0,str(ROOT.parent/'recent'))
    from runtime import Model
    s=Model(key)
    return s,s.batch,s.meta()
NAMES=('base','donor','sham','T','K','both','alt_T','alt_K','alt_both','full')
class Native:
    def __init__(self,s,encode,where,stage):
        self.s=s
        self.encode=encode
        self.site=where
        def basis(k):
            z=stage['results'][f'{where}_{k}']['basis']
            t=np.frombuffer(base64.b64decode(z),dtype='<f4').reshape(-1,RANK*2)
            return torch.tensor(t,device='cuda')
        self.bases=[basis(k)for k in range(2)]
        self.f=facts()
    def group(self,t):return t.unflatten(0,(len(NAMES),self.n))
    def edit(self,m,args):
        x=self.group(args[0].clone())
        assert x.size(2)==1
        assert torch.equal(x[2:],x[:1].expand_as(x[2:]))
        v=x[:,:,0]
        ref,donor=v[:2].float()
        delta=donor-ref
        for start,Q in zip((3,6),self.bases):
            a,b=((delta@q)@q.T for q in Q.chunk(2,dim=1))
            v[start:start+3]=torch.stack([ref+a,ref+b,ref+a+b]).to(v.dtype)
        v[-1]=v[1]
        v[2]=v[0]
        self.count+=1
        return (x.flatten(0,1),*args[1:])
    def run(self,rows):
        self.n=len(rows)
        x=self.encode([self.f[a] for a,b in rows]).repeat(len(NAMES),1)
        self.group(x)[1]=self.encode([self.f[b] for a,b in rows])
        s=self.s
        gen=[]
        past=None
        self.count=0
        for j in range(4):
            def step():
                return s.m(x,past_key_values=past,use_cache=True,logits_to_keep=1)
            if j==1:
                with hook(s.layers[self.site],self.edit):o=step()
            else:o=step()
            past=o.past_key_values
            x=o.logits[:,-1].argmax(1,keepdim=True)
            gen.append(x)
        ids=self.group(torch.cat(gen,1))
        assert self.count==1 and torch.equal(ids[0],ids[2])
        return ids.transpose(0,1).tolist()
@torch.inference_mode()
def main(key):
    torch.set_float32_matmul_precision('highest')
    bs=48 if key=='q25'else 7
    s,encode,meta=network(key)
    d=read(tagged(key,'terms'))
    assert d['meta']==meta
    where=SITE[key]
    out=dict(meta=meta,bs=bs,arms=NAMES,site=where,folds={})
    for fold in FOLDS:
        stage=d['experiments'][str(fold)]
        exp=Native(s,encode,where,stage)
        z=out['folds'][fold]={}
        for tag in ('identical','same_tens'):
            parts=stage['groups'][tag]
            ids=[]
            for j in range(0,len(parts),bs):
                part=parts[j:j+bs]
                batch=part+[part[0]]*(bs-len(part))
                ids.extend(exp.run(batch)[:len(part)])
                if j%(bs*10)==0:print(fold,tag,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            z[tag]=dict(rows=parts,ids=ids)
    save(tagged(key,'greedy'),out)
if __name__=='__main__':main(sys.argv[1])

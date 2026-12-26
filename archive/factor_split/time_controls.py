"""Do learned directions add anything beyond changing the gain with time?"""
import time,hashlib
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from split_plan import ROOT,DATA,STEPS,BATCH,SEEDS, RATE,PROMPTS,TAGS,cases,name,load
from split_engine import Suffix,orthogonal,setup,archive,metadata
from optimize import checksum,Resume
from time_plan import specs,operators

def digest():
    h=hashlib.sha256(checksum().encode())
    for file in (ROOT/'time_plan.py',ROOT/'time_controls.py',DATA/'bases.json.gz'):h.update(file.read_bytes())
    return h.hexdigest()

def fit(t,span,kind,seed):
    gen=torch.Generator(device='cuda').manual_seed(seed)
    if kind=='gain':
        x=torch.zeros(3,2,device='cuda')
        eye=torch.eye(64,device='cuda')
        def basis():return eye*x.sigmoid().sqrt()[:,:,None,None]
        def export():return x.detach().sigmoid().tolist()
    else:
        assert kind=='coded'
        x=torch.randn((3,2,8,4),device='cuda',generator=gen)*8**-.5
        def basis():return orthogonal(x,span)
        def export():return basis().detach().tolist()
    x.requires_grad_(True)
    initial=export()
    check=t.comparison(basis())
    opt=torch.optim.Adam([x],lr=RATE)
    ix=torch.as_tensor(np.random.default_rng(seed).integers(0,t.n,(STEPS,BATCH)),device='cuda')
    hist=[]
    for i,ids in enumerate(ix):
        if i==192:opt.param_groups[0]['lr']*=.2
        opt.zero_grad(set_to_none=True)
        pred=t.logits(ids,basis())
        goal=t.labels[ids].flatten(0,1)-15
        loss=cross_entropy(pred.flatten(0,1),goal.flatten())
        loss.backward()
        hist.append(torch.stack([loss.detach(),x.grad.detach().norm(),(pred.argmax(-1)==goal).float().mean()]))
        opt.step()
    result=dict(initial=initial,final=export(),before=check,after=t.comparison(basis()),history=torch.stack(hist).tolist())
    return result

def learn():
    torch.set_float32_matmul_precision('highest')
    old=load('bases')
    s,table,span=setup()
    assert old['meta']==metadata()and table.tolist()==old['table'] and span.tolist()==old['span']
    hdr={k:old[k]for k in ('meta','bs','steps','rate','rows','prefix')}
    cache=Resume('time_controls',dict(hdr,sha=digest()),[])
    result=dict(hdr,identity=[],fits={})
    for off in [0,1]:
        t=Suffix(s,table,cases('dev'),off,BATCH)
        result['identity'].append(t.diagnostics)
        for kind in ('coded','gain'):
            for seed in SEEDS:
                key=name(kind,seed,off)
                v=cache(key,lambda:fit(t,span,kind,seed))
                result['fits'][key]=v
                losses=np.array(v['history'])[:,0]
                print(key,losses[:10].mean(),losses[-10:].mean(),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        del t
    archive(DATA/'time_fits.json.gz',result)

if __name__=='__main__':learn()

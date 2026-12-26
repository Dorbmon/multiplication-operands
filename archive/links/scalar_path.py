"""Does amplification on H7 also work in the restricted computation?"""
import sys,time,json,gzip
from pathlib import Path
import torch
from bounded import (ROOT,Model,archive,metadata,codebook,NEW,triple,chunks,
                     references,communication,ALL_M,controlled,LATE,plus)
from gain_plan import choose

def trials(batch,mean,cases,choice):
    n=len(cases)
    right=mean[[d-1 for a,b,d in cases]]
    gain,fixed=choice['gain']/100,choice['fixed']/100
    def edit(method):
        def manip(b,add,source,heads):
            def patch(b,weights,h,cache):
                vals=cache.values[:n,1,b.r].float()
                center=mean[:,1].mean(0)-vals
                diff=right[:,1]-vals
                a=weights[:n,7,b.r,None]
                if method in ['mean','neutral','original']:coef=a
                elif method in ['boost','gain']:coef=a*gain
                elif method=='capped':coef=torch.clamp(a*gain,max=1.)
                elif method=='constant':coef=fixed
                else:raise KeyError(method)
                term=coef*diff
                if method in ['boost','neutral']:
                    term=a*center+coef*(diff-center)
                    h[:n,8]=plus(h[:n,8],weights[:n,8,b.r,None]*center)
                if method=='original':
                    h[:n,8]=plus(h[:n,8],weights[:n,8,b.r,None]*diff)
                h[:n,7]=plus(h[:n,7],term)
            b.value_edge(add,None,collect=patch)
        return manip
    def run(method,mlps=ALL_M,late=True):
        return controlled(batch,right,mlps,manip=edit(method),
                    attn={22:LATE}if late else None,stop=communication('all')if late else None)
    for method in ['original','mean','gain','capped','constant','neutral','boost']:
        yield method,run(method)
    for method in ['gain','boost']:
        yield method+'_without20',run(method,[i for i in ALL_M if i!=20])
        yield method+'_only20',run(method,[20])
        yield method+'_without22',run(method,late=False)
        yield method+'_free',run(method,None,False)

@torch.inference_mode()
def run(label):
    choice=choose(json.load(gzip.open(ROOT/'data/gain.json.gz'))['dev'])
    s=Model()
    means=codebook(s)
    if label=='new':
        del s
        s=Model(NEW)
    else:assert label=='original'
    cases=triple('test')
    o=dict(meta=metadata(),prefix=s.prefix,pairs=cases,bs=240,choice=choice,ids={})
    ref=json.load(gzip.open(ROOT/'data'/f'bounded_{label}.json.gz'))
    for num,part in enumerate(chunks(cases,240)):
        t,_,batch=references(s,part)
        def record(k,y):o['ids'].setdefault(k,[]).extend(y.tolist())
        record('target',t)
        record('clean',batch.run()[:len(part)])
        for k,y in trials(batch,means,part,choice):record(k,y)
        for k,h in [('clean','clean'),('target','target'),('original','bounded'),('mean','drop_r8')]:
            if h in ref['ids']:assert o['ids'][k][-len(part):]==ref['ids'][h][240*num:240*num+len(part)],(k,h,num)
        del batch
        print(label,num,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(ROOT/'data'/f'scalar_{label}.json.gz',o)
if __name__=='__main__':
    for name in sys.argv[1:]:run(name)

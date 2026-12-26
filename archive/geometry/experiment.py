"""Repeat the original scan and free replay without changing the original six rows."""
import sys
import time
import torch
from design import HERE,EXTRA
from predict import document,LOCK,read,winners
import checkpoints
checkpoints.MODELS.update(EXTRA)
import runtime
import scoring
from panel import sample
from plans import scan,heads,test,Edit
from followup import auxiliary,verify
from interchange import perform
from free import Greedy

def plus(dev,i):
    plans=heads(dev)
    if f'full{i}' not in plans:
        plans[f'full{i}']=[Edit(i,'v')]
        plans[f'sham{i}']=[Edit(i,'v',src=0)]
        for h in range(dev.o['heads'][i]):
            plans[f'h{i}_{h}']=[Edit(i,'v',(h,))]
    return plans

@torch.inference_mode()
def run(key):
    # A fresh BLAS need not give byte-identical inner products.
    assert document().split('## SHA-256')[0]==LOCK.read_text().split('## SHA-256')[0]
    assert key in EXTRA
    i=winners(read()[key])['primary']
    runtime.DATA=scoring.DATA=HERE/'data'
    model=runtime.Model(key)
    dev_bs,test_bs,cap,bs=18,20,108,5
    dev_cases=sample('dev')
    cases=sample('test')
    def stage(label,pairs,plan,size,cb=None,**info):
        print(key,label,len(plan),time.ctime(),flush=True)
        out=perform(model,pairs,plan,bs=size,cap=cap,callback=cb)
        out.update(bs=size,cap=cap,forecast=i,**info)
        verify(out)
        runtime.archive(key+'_'+label,out)
        return scoring.Scores(out)
    dev=stage('dev',dev_cases,scan(len(model.layers)),dev_bs)
    dev.presentation()
    hs=stage('heads',dev_cases,plus(dev,i),dev_bs)
    selected=scoring.rank_heads(dev,hs)
    stage('test',cases,test(dev,selected),test_bs,auxiliary(model),selection=selected)
    greedy=Greedy(model,dev,selected)
    out=dict(meta=model.meta(),pairs=cases,site=greedy.site,split=greedy.split,
             receiver=greedy.receiver,selected=selected,bs=bs,ids={},forecast=i)
    for j in range(0,len(cases),bs):
        part=cases[j:j+bs]
        ids=greedy.generate(part)
        for k,v in ids.items():out['ids'].setdefault(k,[]).extend(v)
        print('free',key,j,len(part),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    runtime.archive(key+'_free',out)

if __name__=='__main__':run(sys.argv[1])

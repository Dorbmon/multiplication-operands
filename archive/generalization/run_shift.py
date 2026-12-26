"""Frozen all-layer generalization study on the same contrasts and mixed demonstrations."""
import sys
import time
import gzip
import hashlib
import json
import torch
from panel_shift import ROOT,DATA,TASKS,PREFIX,MODELS,OTHER,cases,specification,encode,SITES,selections
from runtime import Model as Text
from run import Model as Whole,Scaled
from batches import Resume

class Panel:
    """Adapt the common intervention engine to the current arithmetic expression."""
    def __init__(self,model,task,rows):
        self.model=model
        self.task=task
        bos=getattr(model,'bos',[])
        self.tokens=encode(model.key,task,rows,bos,model.encode)
        self.r=self.tokens[0]['pos']
        self.e=self.tokens[0]['e']
        self.recipient={}
        self.source={}
        for (n,b,d),a in zip(rows,self.tokens):
            for v,s,q in ((b,'start','base'),(d,'target','goal')):
                # Sweep labels each input by n and its varying digit. Its
                # continuation slot is n times that digit as a lookup key.
                self.recipient[n,v]=a[s]
                self.source[n,n*v]=a[q][:-1]
    def __getattr__(self,k):
        return getattr(self.model,k)
    def batch(self,pairs,continuations):
        x=[self.recipient[n,b]+self.source[n,y]for (n,b),y in zip(pairs,continuations)]
        return torch.tensor(x,device='cuda')

class Task(Scaled):
    def __init__(self,model,plans):
        super().__init__(model,plans)
        self.indices={}
    def out_hook(self,m,a):
        # In a reversed equation there are other input positions between
        # the changed token and '='. Restrict the heads there too. The
        # scoring cursor stays at the equals sign for all five tasks.
        j=self.e
        self.e=self.r+1
        try:return super().out_hook(m,a)
        finally:self.e=j
    def score(self,h):
        vals=self.logits(h.contiguous())
        ix=torch.arange(len(h),device='cuda')
        z=vals[ix,self.j]
        return vals.argmax(-1).tolist(),z.gather(1,self.answers).float().tolist()
    def batch_run(self,pairs,tokens):
        self.j=torch.tensor([q['which']for q in tokens],device='cuda')
        self.answers=torch.tensor([[q[k][q['which']]for k in ['base','goal']]for q in tokens],device='cuda')
        z=self.run(pairs)
        assert z['reference']==z['identity']==z['sham']
        assert all(y[0]==z['reference'][0][i][0]for i,y in enumerate(z['clean'][0]))
        return z

def run(s,task,bs,pilot):
    rows=cases()
    unit=Panel(s,task,rows)
    site=SITES[s.key]
    full=unit.layers[site].self_attn
    heads=full.o_proj.in_features//full.head_dim
    plans=specification(s.key,len(s.layers),heads)
    engine=Task(unit,plans)
    meta={**s.meta(),'prefix':PREFIX}
    h=dict(meta=meta,task=task,rows=rows,bs=bs,tokens=unit.tokens,selection=selections()[s.key],
           plans={k:[vars(t)for t in v]for k,v in plans.items()},heads=engine.heads,levels=len(s.layers))
    name=s.key+'_'+task
    digest=hashlib.sha256()
    for path in [ROOT/'run_shift.py',ROOT/'panel_shift.py',ROOT.parent/'whole'/'run.py',ROOT.parent/'whole'/'scheme.py']:
        digest.update(path.read_bytes())
    cache=Resume('shift_'+name,dict(h,source=digest.hexdigest()),['plans','scoring'])
    h['ids']={}
    h['logits']={}
    for j in range(0,len(rows),bs):
        fn=lambda:engine.batch_run(rows[j:j+bs],unit.tokens[j:j+bs])
        value=fn() if pilot else cache(j,fn)
        for k,(t,z)in value.items():
            h['ids'].setdefault(k,[]).extend(t)
            h['logits'].setdefault(k,[]).extend(z)
        print(s.key,task,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if pilot:return
    path=DATA/(name+'.json.gz')
    tmp=path.with_suffix('.part')
    tmp.write_bytes(gzip.compress(json.dumps(h,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    tmp.replace(path)

@torch.inference_mode()
def main(key,bs,tasks):
    assert key in MODELS
    pilot='pilot'in tasks
    todo=[k for k in TASKS if ((not tasks)or k in tasks) and (pilot or not (DATA/(key+'_'+k+'.json.gz')).exists())]
    if not todo:return
    s=Whole(key)if key in OTHER else Text(key)
    for task in todo:run(s,task,bs,pilot)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3:])

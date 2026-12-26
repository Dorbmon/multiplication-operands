"""Evaluate ranked channel groups on the unchanged 200 free left-input problems."""
import time,sys
import torch
from runtime import Model,archive
from scoring import load
from batches import Resume
from left_plan import panel,four
from routes_answer import Use
from attribution_plan import unpack

class Deliver(Use):
    def __init__(self,s):
        q=load(s.key+'_attribution')
        o=q['test']
        self.site=q['site']
        self.s=s
        assert q['meta']==s.meta()
        self.labels=q['labels']
        self.names=['B','X','Y','J','sham','actual','pair']+self.labels
        self.ix={tuple(r):i for i,r in enumerate(o['rows'])}
        self.table=torch.from_numpy(unpack(o['packed'],o['shape'])).to('cuda',dtype=torch.bfloat16)
        assert self.table.shape[:2]==(300,2+len(self.labels))

@torch.inference_mode()
def main(key,bs):
    s=Model(key)
    exp=Deliver(s)
    cases=panel()
    out=dict(meta=s.meta(),site=exp.site,plans=exp.labels,cases=cases,bs=bs,ids={},diff=[])
    stage=Resume(key+'_attribution_answer',out,['routes_answer','attribution','attribution_plan','attribution_answer','left_plan'])
    for i in range(0,len(cases),bs):
        ids,err=stage(i,lambda:exp.run(cases[i:i+bs]))
        for k,v in ids.items():out['ids'].setdefault(k,[]).extend(v)
        out['diff'].extend(err)
        if i%(5*bs)==0:print(key,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(key+'_attribution_answer',out)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))

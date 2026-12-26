"""Evaluate timed controls in the same batched decoder as the original fits."""
import hashlib,time
import numpy as np
import torch
from time_controls import digest,Resume
from time_plan import specs,operators
from split_engine import Batch,setup,metadata,archive,add_read,difference,divide,Model
from split_plan import ROOT,DATA,SEEDS,PROMPTS,TAGS,load,name

def interventions(table,changes,bases,ps):
    delta=difference(table,ps)
    total=delta[:,None,None,:].expand(-1,3,2,-1)
    for s in SEEDS:
        for offset in [0,1]:
            k=name('timed',s,offset)
            q=torch.tensor(bases['fits'][k]['final'],device='cuda')
            v=divide(delta,q)
            yield k+'_high',v[:,0]
            yield k+'_low',v[:,1]
    i,j=np.array(ps)[:,1:].T-1
    for key,c in changes.items():
        vector=torch.tensor(c[i,j],device='cuda',dtype=torch.float32)
        yield key+'_high',vector
        yield key+'_low',total-vector

def run(s,table,changes,bases,ps):
    b=Batch(s,[(n,b)for n,b,d in ps])
    y=dict(clean=b.run(steps=4).tolist())
    for k,value in interventions(table,changes,bases,ps):
        y[k]=b.run(lambda t,add:add_read(t,add,value),steps=4).tolist()
    return y

@torch.inference_mode()
def main():
    s,table,_=setup()
    base,controls=load('bases'),load('time_fits')
    assert base['table']==table.tolist()and base['meta']==controls['meta']==metadata()
    changes=operators(base,controls)
    h=hashlib.sha256(digest().encode())
    h.update((ROOT/'time_replay.py').read_bytes())
    h.update((DATA/'time_fits.json.gz').read_bytes())
    for tag in ('dev',*TAGS):
        if tag=='alternate':
            del s
            s=Model(PROMPTS[1])
        old=load(tag)
        hdr={k:v for k,v in old.items()if k!='ids'}
        assert hdr['prefix']==s.prefix
        bs=old['bs']
        stage=Resume('time_'+tag,dict(hdr,sha=h.hexdigest()),[])
        result=dict(hdr,ids={})
        for i in range(0,len(old['rows']),bs):
            record=stage(i,lambda:run(s,table,changes,base,old['rows'][i:i+bs]))
            for k,v in record.items():
                if k in old['ids']:assert v==old['ids'][k][i:i+bs]
                result['ids'].setdefault(k,[]).extend(v)
            print(tag,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        archive(DATA/('time_'+tag+'.json.gz'),result)
if __name__=='__main__':main()

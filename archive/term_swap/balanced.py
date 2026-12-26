"""Refit both decompositions with the same valid hundreds token and six outcomes."""
import hashlib
import os
import sys
import time
from pathlib import Path
import torch
import train
from bridge import model_for
from protocol import ROOT, SEED, SITE, FOLDS, aligned
from train import tagged, read, save

def main(key):
    torch.set_float32_matmul_precision('highest')
    start=read(tagged(key,'terms'))
    site=SITE[key]
    model=model_for(key)
    assert model.meta==start['meta']
    assert model.clean.tolist()==start['clean']
    data=hashlib.sha256()
    for i,x in model.bank.items():
        data.update(x.cpu().numpy().tobytes())
    assert data.hexdigest()==start['bank_hash']
    record=dict(meta=model.meta,site=site,sha=data.hexdigest(),results=[])
    for script in ('balanced','train','bridge','protocol'):
        data.update((ROOT/(script+'.py')).read_bytes())
    cache=os.getenv('TRIAL_CACHE')
    for fold in FOLDS:
        groups={**start['experiments'][str(fold)]['groups']}
        groups['train']=[[a,b]for a,b in groups['train']if aligned(model.rows[a],model.rows[b])]
        assert len(groups['train'])==[1524,1634,1770][fold]
        for seed in range(SEED,SEED+3):
            for alt in (0,1):
                train.SEED=seed
                tag=f'{fold}_{seed}_{alt}'
                p=Path(cache)/'balanced'/data.hexdigest()/(tag+'.json.gz')if cache else None
                if p is not None and p.exists():
                    result=read(p)
                else:
                    # Test labels are never passed to the fitting code.
                    q,_,trace=train.fit(model,groups['train'],site,alt,False)
                    result=dict(fold=fold,seed=seed,offset=alt,basis=train.encode(q),
                                trace=trace,ids={})
                    for label,rows in groups.items():
                        y=train.predict(model,train.long(rows),site,q)
                        result['ids'][label]=y.tolist()
                    if p:
                        p.parent.mkdir(parents=True,exist_ok=True)
                        save(p,result)
                    print(key,tag,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
                record['results'].append(result)
    save(tagged(key,'balanced'),record)

if __name__=='__main__':main(sys.argv[1])

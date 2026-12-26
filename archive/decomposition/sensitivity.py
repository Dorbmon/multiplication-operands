"""Diagnostic controls after the first full sweep. Keep the intervention site fixed."""
import gzip
import json
import torch
import numpy as np
from exchange import (pairs_by_set,fit,Frozen,DATA,SEED,RANK,STEPS,archive,result,show,onehot)
from panel import six, cases
SITE=19
AXES=('tens','units','rhs','high','low','equation')

def indices(rows,axis,strict=False):
    if not strict:return pairs_by_set(axis)
    return {s:onehot([(i,j) for i,j in cases(s=='dev',axis) if six(rows[i],rows[j])]) for s in ['dev','test']}

def sweep():
    torch.set_float32_matmul_precision('highest')
    m=Frozen()
    orig=json.load(gzip.open(DATA/'exchange.json.gz'))
    assert orig['selected'][0]==SITE and m.clean.tolist()==orig['clean']
    out=dict(site=SITE,steps=STEPS,axes={})
    weights={}
    for axis in AXES:
        for strict in ([False,True] if axis in ['tens','equation'] else [False]):
            name=axis+('_six' if strict else '')
            idx=indices(m.rows,axis,strict)
            data=result(m,idx)
            out['axes'][name]=data
            settings=[(SEED,RANK),(SEED+1,RANK),(SEED+2,RANK)] if not strict else [(SEED,RANK)]
            if axis=='tens' and not strict:settings+=[(SEED,r) for r in [1,4,16]]
            for seed,r in settings:
                for off in [0,1]:
                    tag=f'{seed}_{r}_{off}'
                    print('Fitting',name,tag,flush=True)
                    if name=='tens' and seed==SEED and r==RANK:
                        data['runs'][tag]=orig['runs'][str(SITE)][str(off)]
                        weights[name+'_'+tag]=np.load(DATA/'bases.npz')[f'{SITE}_{off}']
                        continue
                    before,q,trace=fit(m,idx['dev'],SITE,off,r,seed)
                    weights[name+'_'+tag]=q.detach().cpu().numpy()
                    runs=data['runs'][tag]={'trace':trace}
                    for kind,pairs in idx.items():
                        y=m.predictions(pairs,SITE,q)
                        show(kind,y,m,pairs,off)
                        runs[kind]=y.tolist()
                    if seed==SEED and r==RANK and off==0:
                        data['random']=m.predictions(idx['test'],SITE,before).tolist()
                        data['full']=m.entire(idx['test'],SITE).tolist()
            if name=='tens':
                for k in ['random','full']:data[k]=orig['runs'][str(SITE)][k]
            archive(DATA/'sensitivity.json.gz',out)
            np.savez_compressed(DATA/'robust.npz',**weights)

if __name__=='__main__':sweep()

"""Repeat complementary channel edits while changing what each mask has seen."""
import sys
import time

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

from runtime import Model,archive,read
from batches import Resume
from channel_fit import Program,BS,STEPS,LR
from channel_fit_plan import key_for,unpack,grid,SITES
from channel_report import array
from channel_routes import Trial
from channel_splits_plan import split,evaluation,folds,spec


@torch.no_grad()
def free(s,proto,rows,design,bs,width):
    result=[]
    for i in range(0,len(rows),bs):
        part=Trial(s,rows[i:i+bs],proto,design,width).get()
        result.append(part)
    return result


def procedure(s,proto,saved,fold,bs,width,pilot):
    train=split(fold)
    idx=evaluation(fold)
    if pilot:
        train=train[:bs]
        idx=idx[:bs]
    grid0=grid()
    rows=[grid0[j] for j in idx]
    out=dict(train=train,indices=idx,fits={})
    full=np.ones(saved['shape'],dtype=np.float32)
    def route(mask,a=.5,data='mean'):
        return mask,np.full(3,a,dtype=np.float32),data
    design={'original':route(0*full,0.),'full':route(full,1.),'actual':route(full,1.,'actual')}
    for rule in (0,1):
        keys=[]
        if fold!='tens':program=Program(s,proto,rule,bs,rows=train)
        for a,seed in spec():
            if a!=rule or pilot and seed!=760:continue
            label=key_for(a,seed,'binary')
            if fold=='tens':fit=saved['fits'][label]
            else:fit=program.fit(seed,'binary',pilot)
            out['fits'][label]=dict(fit)
            keys.append(label)
            z=unpack(fit)
            design[label+'_high']=route(z)
            design[label+'_low']=route(1-z)
        if fold!='tens':del program
        # Use a new evaluation object only after optimization of every seed.
        with torch.no_grad():
            test=Program(s,proto,rule,bs,rows=rows)
            for label in keys:
                mask=torch.tensor(unpack(out['fits'][label]),device='cuda')
                batches=torch.arange(len(test.labels),device='cuda').split(2*BS)
                pred=torch.cat([test.evaluate(ix,mask).argmax(-1) for ix in batches])
                out['fits'][label]['test_digits']=pred.tolist()
            del test
    out['arms']=list(design)
    if fold=='tens':
        out['training_free']=free(s,proto,train,design,bs,width)
    out['parts']=free(s,proto,rows,design,bs,width)
    if pilot:
        ref=read('q25_channel_test_original')
        for i,name in enumerate(out['arms']):
            if fold!='tens' and i>=3:continue
            a=ref['names'].index(name)
            full=np.concatenate([p['ids'][a] for p in ref['parts']])
            assert np.array_equal(full[idx],out['parts'][0]['ids'][i])
    return out


def main(bs,width,pilot=False):
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    assert not torch.backends.cuda.matmul.allow_tf32
    s=Model('q25')
    s.m.float()
    baseline=read('q25_channel_routes_original')
    saved=read('q25_channel_fit')
    code=baseline['cal']['prototypes']
    assert code['sha256']==saved['prototypes']
    proto=torch.tensor(array(code),device='cuda')
    name='q25_channel_splits'
    out=dict(key='q25',meta=dict(s.meta(),dtype='float32',attention='math',tf32=False),
             site=SITES['q25'],bs=bs,width=width,steps=STEPS,rate=LR,prototypes=code['sha256'],
             reference={k:v['sha256'] for k,v in saved['fits'].items()},cases=grid())
    stage=Resume(name+('_pilot' if pilot else ''),out,
                 ['channel_splits','channel_splits_plan','channel_fit','channel_fit_plan',
                  'channel_routes','channel_plan','../factor_split/split_plan'])
    with sdpa_kernel(SDPBackend.MATH):
        out['runs']={}
        for fold in folds():
            def run():return procedure(s,proto,saved,fold,bs,width,pilot)
            z=out['runs'][fold]=run() if pilot else stage(fold,run)
            print(fold,len(z['indices']),time.ctime(),torch.cuda.max_memory_allocated()/2**30,
                  max(p['error'] for p in z['parts']),flush=True)
            if pilot and fold=='number0':break
    if not pilot:archive(name,out)


if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))

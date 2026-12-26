"""Test the fixed binary assignments and controls with genuine greedy continuation."""
import sys
import time

import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

from runtime import Model,archive,read
from batches import Resume
from channel_routes import Trial
from channel_report import array
from channel_fit_plan import SITES,PROMPTS,decode,grid,recipes


@torch.inference_mode()
def main(key,bs,width,pilot=False):
    torch.set_float32_matmul_precision('highest')
    if key=='q35s':torch.backends.cudnn.allow_tf32=False
    assert not torch.backends.cuda.matmul.allow_tf32
    s=Model(key)
    s.m.float()
    fit=read(key+'_channel_fit')
    assert tuple(fit['shape'])==(len(s.layers)-SITES[key],3,s.c.intermediate_size)
    design=decode(fit['fits'],tuple(fit['shape']))
    rows=grid()
    if pilot:rows=rows[:bs]
    with sdpa_kernel(SDPBackend.MATH):
        for tag,prefix in PROMPTS.items():
            s.prefix=prefix
            s.r=len(s.encode(prefix+'37*'))
            s.e=s.r+1
            base=read(key+'_channel_routes_'+tag)
            code=base['cal']['prototypes']
            assert code['sha256']==fit['prototypes']
            assert not s.bos and base['cases'][:len(rows)]==rows
            means=torch.tensor(array(code),device='cuda')
            name=key+'_channel_test_'+tag
            out=dict(meta=dict(s.meta(),dtype='float32',attention='math',tf32=False),
                     key=key,site=SITES[key],tag=tag,cases=rows,bs=bs,width=width,
                     masks={k:z['sha256'] for k,z in fit['fits'].items()},prototypes=fit['prototypes'],
                     recipes=recipes(),names=list(design))
            stage=Resume(name+('_pilot' if pilot else ''),out,
                         ['channel_test','channel_fit_plan','channel_routes','channel_plan','../factor_split/split_plan'])
            out['parts']=[]
            for i in range(0,len(rows),bs):
                def run():return Trial(s,rows[i:i+bs],means,design,width).get()
                part=run() if pilot else stage(i,run)
                out['parts'].append(part)
                print(key,tag,i,len(rows),time.ctime(),torch.cuda.max_memory_allocated()/2**30,
                      part['error'],flush=True)
            if not pilot:archive(name,out)


if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

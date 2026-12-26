"""Development-only choices, followed by the same frozen tests in each release."""
import sys
import time
import torch
from panel import sample
from scoring import Scores,load,chosen_sites,rank_heads
from runtime import Model,archive
from interchange import perform,scan

from plans import heads,test
def auxiliary(model):
    def make(part):
        def other(n):
            return (50 if n%10==8 else 20)+(n+5)%10
        alt=[(other(n),d) for n,b,d in part]
        same=[(other(n),b) for n,b,d in part]
        goal=[n*d for n,b,d in part]
        return dict(other=model.batch(alt,goal),same=model.batch(same,goal))
    return make

def verify(out):
    s=Scores(out)
    for k in ['identity','sham']:
        if k not in out['ids']:continue
        print(k,'equal argmax',out['ids'][k]==out['ids']['reference'],'equal logits',
            out['digit_logits'][k]==out['digit_logits']['reference'],flush=True)
        assert out['ids'][k]==out['ids']['reference']
    assert s.native_first.all(),int(s.native_first.sum())
    print('eligible',int(s.ok.sum()),len(s.n),flush=True)

@torch.inference_mode()
def main(key,phases):
    model=Model(key)
    dev_bs=18 if key=='q4' else 54
    test_bs=20 if key=='q4' else 40
    for phase in phases:
        print('stage',phase,time.ctime(),flush=True)
        if phase=='dev':
            out=perform(model,sample('dev'),scan(len(model.layers)),bs=dev_bs)
        else:
            dev=Scores(load(key+'_dev'))
            if phase=='heads':
                out=perform(model,sample('dev'),heads(dev),bs=dev_bs)
            elif phase=='test':
                selected=rank_heads(dev,Scores(load(key+'_heads')))
                out=perform(model,sample('test'),test(dev,selected),bs=test_bs,callback=auxiliary(model))
                out['selection']=selected
            else:raise ValueError(phase)
        out['bs']=test_bs if phase=='test' else dev_bs
        archive(key+'_'+phase,out)
        verify(out)

if __name__=='__main__':main(sys.argv[1],sys.argv[2:])

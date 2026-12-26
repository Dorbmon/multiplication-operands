"""Distinguish four predictions, test factor recombination and decimal boundaries."""
import time
import random
import gzip,json
import torch
from engine import ROOT,Model,ALL,PAIR,Batch,archive,metadata,edit
from grid import DEMO,DEV,chunks
from paths import triple
from crossed import natural,swap

def design():
    rng=random.Random(616)
    out=[]
    for n,b,d in triple('test'):
        mset=[m for m in range(10,100) if m//10 in DEV and m%10!=n%10 and min(m*b,m*d)>=100 and
              (m,b) not in DEMO and (m,d) not in DEMO and len({n*b//100,n*d//100,m*b//100,m*d//100})==4]
        if mset:out.append((n,b,d,rng.choice(mset)))
    return out

def adjacent():
    rng=random.Random(292)
    out=[]
    for m in range(10,99):
        if m%10==9:continue
        for d in range(2,10):
            if m*d<100 or m*d//100==(m+1)*d//100 or (m,d) in DEMO or (m+1,d) in DEMO:continue
            choices=[(n,b,z,m) for n,b,z in triple('test') if z==d and n//10!=m//10 and
                     len({n*b//100,n*d//100,m*d//100,(m+1)*d//100})==4]
            out+=rng.sample(choices,min(48,len(choices)))
    return out

def left_right(left,right,lh=ALL,rh=PAIR):
    def modify(batch,add):
        if left is not None:
            for k,off in enumerate([-3,-2]):
                batch.value_edge(add,left[:,:,k],heads=lh,offset=off)
        if right is not None:batch.value_edge(add,right,heads=rh)
    return modify

@torch.inference_mode()
def run():
    s=Model()
    units=json.load(gzip.open(ROOT/'data'/'ranking.json.gz'))['groups']['top']
    for name,cases in [('four',design()),('adjacent',adjacent())]:
        out=dict(meta=metadata(),pairs=cases,arms={},first={})
        for j,c in enumerate(chunks(cases,192)):
            b=Batch(s,[(n,a) for n,a,d,m in c])
            def keep(k,y):
                out['arms'].setdefault(k,[]).extend(y.tolist())
            keep('clean',b.run())
            tgt=natural(s,[(n,d) for n,a,d,m in c])
            keep('right',tgt['answer'])
            donor=natural(s,[(m,d) for n,a,d,m in c])
            keep('donor',donor['answer'])
            def first(key,source):
                for site in ['7','78','m16','m17','m18','m19','m20','m21','m22','m23','ztop']:
                    y=b.run(swap(source,site,units),steps=1)
                    out['first'].setdefault(key+site,[]).extend(y[:,0].tolist())
            if name=='four':
                first('',donor)
                alt=Batch(s,[(m,a) for n,a,d,m in c])
                keep('left',alt.run())
                left=alt.past.layers[16].values[:,:,alt.r-3:alt.r-1].clone()
                del alt
                # The response md is never used for the value composition.
                keep('R',b.run(left_right(None,tgt['v'])))
                for h,heads in [('1011',(10,11)),('all',ALL)]:
                    keep('L'+h,b.run(left_right(left,None,heads)))
                    keep('LR'+h,b.run(left_right(left,tgt['v'],heads)))
                keep('LRall14',b.run(left_right(left,tgt['v'],ALL,ALL)))
            else:
                second=natural(s,[(m+1,d) for n,a,d,m in c])
                keep('next',second['answer'])
                first('lo_',donor)
                first('hi_',second)
            print(name,j,len(c),time.ctime(),flush=True)
            del b
        archive(ROOT/'data'/(name+'.json.gz'),out)
if __name__=='__main__':run()

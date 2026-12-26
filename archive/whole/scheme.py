"""Selection and enumeration for the answer-token comparison. No model loads."""
import gzip
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'recent'))
from scoring import Scores,rank_heads
from panel import DEV,EXCLUDE,sample,rectangles
from plans import Edit,scan

MODELS={
'sm2':('HuggingFaceTB/SmolLM2-1.7B','effd688a12921b4cc83e3312b6feb579f70f9c71',2),
'sm3':('HuggingFaceTB/SmolLM3-3B','a07cc9a04f16550a088caea529712d1d335b0ac1',1),
'olmo':('allenai/OLMo-2-0425-1B','a1847dff35000b4271fa70afc5db10fd29fedbdf',1),
'g41':('ibm-granite/granite-4.1-3b-base','dacb9cb9157bec98e99b09f285c92a4d58405c96',1),
'g42':('ibm-granite/granite-4.2-3b','4e9c275e232f10211ec88644d106a1f6a1b60e06',1),
}

def load(key,stage):
    return json.load(gzip.open(ROOT/'data'/f'{key}_{stage}.json.gz'))

def equals():
    out=[]
    for n in range(10,100):
        if n//10 in DEV:continue
        for b in range(1,10):
            for d in range(1,10):
                if b==d or min(n*b,n*d)<100 or n*b%d:continue
                m=n*b//d
                if not 10<=m<100:continue
                if any(row in EXCLUDE for row in [(n,b),(n,d),(m,d)]):continue
                out.append([n,b,d,m])
    return out

def answer(meta,numbers):
    return np.asarray([meta['answers'][int(t)-100]+meta['nl'] for t in numbers])

class Local(Scores):
    def __init__(self,o):
        self.o=o
        n,b,d=np.asarray(o['pairs']).T
        m=o['meta']
        self.n,self.b,self.d=n,b,d
        self.levels=len(o['heads'])
        self.kinds=m['layers']
        self.base=answer(m,n*b)
        self.goal=answer(m,n*d)
        ids={k:np.array(v)for k,v in o['ids'].items()}
        assert self.base.shape==self.goal.shape==(len(n),m['steps'])
        assert np.all(self.base[:,0]!=self.goal[:,0])
        assert all(v.shape==self.goal.shape for v in ids.values())
        assert np.array_equal(ids['identity'],ids['reference'])
        assert np.array_equal(ids['clean'][:,0],ids['reference'][:,0])
        self.hits={k:(v==self.goal).all(1)for k,v in ids.items()}
        self.ok=(ids['clean']==self.base).all(1)&self.hits['target']
        self.values={}
        for k,v in o['digit_logits'].items():
            a=np.asarray(v)
            assert a.shape==(len(n),2) and np.isfinite(a).all()
            self.values[k]=a[:,1]-a[:,0]

def head_search(dev):
    i=dev.select()['edge']
    plan={'identity':[Edit(i,'v',src=0)],f'full{i}':[Edit(i,'v')]}
    for h in range(dev.o['heads'][i]):plan[f'h{i}_{h}']=[Edit(i,'v',(h,))]
    for j in range(i,dev.levels):plan[f'm{i}_{j}']=[Edit(i,'v'),Edit(j,'block')]
    return plan

def selection(dev,heads):
    i=dev.select()['edge']
    order=sorted(range(dev.o['heads'][i]),key=lambda h:heads.rank(f'h{i}_{h}'),reverse=True)
    receiver=min(range(i,dev.levels),key=lambda j:heads.rank(f'm{i}_{j}'))
    return {i:dict(order=order,receiver=receiver)}

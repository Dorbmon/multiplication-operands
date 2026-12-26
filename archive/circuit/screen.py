"""Exploratory selection with development multiplicands only."""
import torch,time,sys
from engine import Model,archive,ROOT,metadata
from paths import references,triple
from circuit_test import codebook,controlled,ALL_M
from grid import chunks
L=range(17,24)
def conditions(stage):
    if stage=='layers':
        yield 'mlps',{}
        yield 'all',{i:None for i in L}
        for i in L:
            yield f'add{i}',{i:None}
            yield f'drop{i}',{j:None for j in L if j!=i}
    else:
        for i in map(int,stage.split(',')):
            yield f'all{i}',{i:None}
            for h in range(14):yield f'head{i}.{h}',{i:[h]}

@torch.inference_mode()
def run(stage):
    s=Model()
    mean=codebook(s)
    # A fixed subsample to screen without using test multiplicands.
    cases=triple('dev')[::3]
    out=dict(meta=metadata(),pairs=cases,arms={})
    for j,c in enumerate(chunks(cases,240)):
        target,v,b=references(s,c)
        mean_v=mean[[d-1 for _,_,d in c]]
        def add(name,x):out['arms'].setdefault(name,[]).extend(x.tolist())
        add('target',target)
        add('clean',b.run()[:len(c)])
        for name,active in conditions(stage):
            add(name,controlled(b,mean_v,ALL_M,attn=active))
        archive(ROOT/'data'/f'screen_{stage}.json.gz',out)
        print(j,time.ctime())
if __name__=='__main__':run(sys.argv[1])

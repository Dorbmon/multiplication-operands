"""A two-token prefix in which the next token is an operator."""
import itertools,random
import numpy as np
from panel_shift import cases,sample,EXCLUDE
from scoring import load
from unseen_plan import masks

PREFIX='5*39=195\n65+9=74\n86-7=79\n'
SITE=15
ORDER=tuple(itertools.permutations(range(1,10),2))
NAMES=['base','target','lag','early','late','keep512','drop512','random512','predicted','negative','plus']
HEADS=list(range(8))

def rows():
    excluded={(n,min(b,d),max(b,d))for n,b,d in list(sample('test'))+list(sample('dev'))+cases()}
    banned=EXCLUDE|{(39,5),(24,7)}
    rng=random.Random(859425)
    out=[]
    for n in range(10,100):
        q=[(b,d)for b,d in itertools.combinations(range(1,10),2)if n*b>=100 and n*b//100!=n*d//100
              and(n,b,d)not in excluded and not {(n,b),(n,d)}&banned]
        for b,d in rng.sample(q,min(len(q),2)):
            if rng.randrange(2):b,d=d,b
            out.append([n,b,d])
    assert len({n for n,b,d in out})==77
    return out

def channel_masks():
    a=load('q35s_unseen')
    g=a['folds']['0']['gradients']
    offsets={int(i):v for i,v in a['offsets'].items()}
    m=masks(np.mean(g['all'],axis=0),np.mean(g['few'],axis=0),offsets)
    keys=['keep512','drop512','random512']
    assert len(m[keys[0]])==len(m[keys[2]])==512
    return {j:[int(x)for x in m[j]]for j in keys},offsets

def arms():
    # Supply the separately specified source for each value.
    a={k:[k,j,HEADS] for k,j in [('clean','clean'),('target','target')]}
    def put(name,s='unchanged',o='unchanged',heads=HEADS):
        a[name]=[s,o,heads]
    put('identity','live_base','live_base')
    for label,s,o in [('S','live','unchanged'),('O','unchanged','live'),('SO','live','live')]:
        put(label,s,o)
        for i in HEADS:put(label+str(i),s,o,[i])
        if label=='SO':
            for i in HEADS:put('omit'+str(i),s,o,[k for k in HEADS if i!=k])
            put('pair',s,o,[0,3])
    put('same','base','base')
    put('prefix','target','target')
    put('plus','target','plus')
    put('operator','unchanged','lag')
    for k in NAMES[2:-1]:put(k,'target',k)
    put('prior_S','prior')
    put('prior_O','unchanged','predicted')
    put('prior','prior','predicted')
    put('opposite','prior','negative')
    put('average','prior','average')
    return a

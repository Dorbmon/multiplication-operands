"""Derive a common arithmetic panel without using any model outputs."""
from pathlib import Path
import itertools,sys,random,gzip,json
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
sys.path.insert(0,str(ROOT.parent/'recent'))
sys.path.insert(0,str(ROOT.parent/'whole'))
from panel import DEV,EXCLUDE,sample
from plans import Edit
from checkpoints import MODELS as DIGIT
from scheme import MODELS as OTHER
MODELS=list(DIGIT)+list(OTHER)
SITES=dict(zip(MODELS,(16,15,19,19,34,27,17,20,11,34,34),strict=True))
PREFIX='24*7=168\n56+6=62\n82-8=74\n'
TASKS=('mul','add','sub','reverse','wide')
def fact(task,n,b):
    if task=='mul':return f'{n}*{b}=',n*b
    if task=='add':return f'{n}+{b}=',n+b
    if task=='sub':return f'{n}-{b}=',n-b
    if task=='reverse':return f'{b}*{n}=',n*b
    if task=='wide':return f'{n}*{40+b}=',n*(40+b)
    raise ValueError(task)
def cases():
    excluded={(n,min(b,d),max(b,d)) for n,b,d in sample('test')}
    rng=random.Random(42076)
    pairs=[]
    for n in range(10,100):
        if n//10 in DEV:continue
        for b,d in itertools.combinations(range(1,10),2):
            if (n,b,d)in excluded or any((n,j)in EXCLUDE for j in [b,d]):continue
            def valid(task,width):
                x,y=[str(fact(task,n,j)[1])for j in (b,d)]
                return len(x)==len(y)==width and x[0]!=y[0]
            if not all(valid(task,w)for task,w in zip(TASKS[:3],[3,2,2])):continue
            if rng.randrange(2):b,d=d,b
            assert all(1000<=fact('wide',n,j)[1]<10000 for j in (b,d))
            pairs.append([n,b,d])
    assert len(pairs)==99 and len(set(n for n,b,d in pairs))==19
    return pairs
def selections():
    s=json.loads((ROOT.parent/'recent'/'stability.json').read_text())
    assert set(s)==set(MODELS)
    assert all(d['site']==SITES[k] for k,d in s.items())
    return s
def specification(key,levels,heads):
    d=selections()[key]
    i=d['site']
    q={'identity':[Edit(0,'R',src=0)],'sham':[Edit(i,'v',src=0)]}
    for j in range(levels):
        for label in ['R','v']:q[f'{label}{j}']=[Edit(j,label)]
    for h in range(heads):q['head'+str(h)]=[Edit(i,'v',(h,))]
    q['pair']=[Edit(i,'v',tuple(d['pair']))]
    q['held']=[Edit(i,'v'),Edit(d['mlp'],'block')]
    if key=='q4':
        q['four']=[Edit(i,'v',(9,10,12,13))]
        q['both']=[Edit(i,'v'),Edit(31,'v')]
    return q

def encode(key,task,pairs,bos,tokenize):
    rows=[]
    for n,b,d in pairs:
        words=[]
        for x in [b,d]:
            prompt,num=fact(task,n,x)
            whole=PREFIX+prompt
            query=bos+tokenize(whole)
            answer=tokenize(str(num))
            end=tokenize('\n')
            assert len(end)==1
            assert query+answer+end==bos+tokenize(whole+str(num)+'\n')
            words.append([query,answer+end])
        (start,base),(target,goal)=words
        assert len(start)==len(target)and len(base)==len(goal)
        where=[i for i,(u,v) in enumerate(zip(start,target))if u!=v]
        assert len(where)==1 and where[0]<len(start)-1 and start[-1]==target[-1]
        if task!='reverse':assert where[0]==len(start)-2
        else:assert where[0]==len(bos+tokenize(PREFIX))
        j=next(i for i,(u,v)in enumerate(zip(base,goal))if u!=v)
        rows.append(dict(start=start,target=target,base=base,goal=goal,pos=where[0],e=len(start)-1,which=j))
    assert len({(v['pos'],v['e'],len(v['base'])) for v in rows})==1
    return rows
def read(k,task):
    return json.load(gzip.open(DATA/(k+'_'+task+'.json.gz')))

"""Length-change controls and panel selection. No model imports."""
import gzip,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
sys.path.insert(0,str(ROOT.parent/'sparse'))
from sparsity import DEV,DEMO,PROMPTS,TAGS,match
FIELDS=('pred','logits')
SITES={'matched':('T','U','O','R','E','F'),'right':('R','E','F')}
OFFSET=dict(T=-3,U=-2,O=-1,R=0,E=1,F=2)
FIXED=((22,2),(58,1),(56,5),(83,4))
def load(k):
    return json.load(gzip.open(DATA/(k+'.json.gz')))

def examples(task,split):
    base=[(n,b)for n in range(10,100) if (n//10 in DEV)==(split=='dev')for b in range(1,10)
           if (n,b)not in DEMO]
    if task=='matched':
        a=[(n,b,m,d)for n,b in base for m,d in base if n*b<100 and n*b==m*d//10]
    else:
        assert task=='right'
        a=[(n,b,m,d)for n,b in base for m,d in base if n==m and n*b<100<=m*d]
    return a+[(m,d,n,b)for n,b,m,d in a]

def encode(nums):
    return np.array([[15+int(x)for x in str(z)]+[198] if z>=100 else [15+z//10,15+z%10,198,-1] for z in nums])

def arm(group,j,pos):
    return f'{group}_{j}_{pos}'

def specs(task):
    return [(j,p)for j in range(24)for p in SITES[task]]
def eligible(data):
    n,b,m,d=np.array(data['rows']).T
    return match(data['base'],n*b)&match(data['alt'],m*d)

def measures(result,nums):
    y=np.array(result['pred'])
    a=np.array(result['logits'])
    assert a.shape==(len(y),11)and np.isfinite(a).all() and y.shape==nums.shape
    cls=np.where(y==198,10,y-15)
    valid=((y>=15)&(y<=24))|(y==198)
    assert np.array_equal(a[valid].argmax(1),cls[valid])
    long=nums>=100
    length=np.where(long,(y>=15)&(y<=24),y==198)
    margin=(a[:,:10].max(1)-a[:,10])*np.where(long,1,-1)
    return length,y==encode(nums)[:,2],margin

def ranking(data,keys):
    n,b,m,d=np.array(data['rows']).T
    ok=eligible(data)
    def criterion(k):
        v,_,delta=measures(data['predictions'][k],m*d)
        return (-int(v[ok].sum()),-float(delta[ok].mean()))
    return sorted(keys,key=criterion)

def choose(data,task,group):
    by_name={arm(group,j,p):[j,p]for j,p in specs(task)}
    return by_name[ranking(data,by_name)[0]]
def pick_heads(data,group):
    by_name={f'{group}_head_{h}':h for h in range(14)}
    return [by_name[k]for k in ranking(data,by_name)[:2]]

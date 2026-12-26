"""Head choices for reads of the right operand before block 16."""
import numpy as np

from partition_plan import HERE,BACKGROUND,PROMPTS,test
from settings import development

BLOCKS=(10,14)
MASK=(1<<14)-1
EARLY=tuple(range(16))
# Default digit, alternative digit, changed K and V masks at 10 and 14.
# 0 uses the fixed right input, 1 the requested one, 2 the digit one.


def plans(chosen=None):
    z={'fixed':(0,1,0,0,0,0),'match':(1,0,0,0,0,0)}
    for i in BLOCKS:
        for h in range(14):
            bit=1<<h
            mask=tuple(bit if j==i else 0 for j in BLOCKS for _ in range(2))
            z[f'give{i}h{h}']=(0,1,*mask)
            z[f'drop{i}h{h}']=(1,0,*mask)
    if chosen is None:return z
    assert len(chosen)==2 and all(type(h)==int and 0<=h<14 for h in chosen)
    for k in (*BLOCKS,'pair'):
        mask=tuple(MASK if k in (i,'pair') else 0 for i in BLOCKS for _ in range(2))
        z[f'only{k}']=(0,1,*mask)
        z[f'drop{k}']=(1,0,*mask)
    rest=tuple(MASK^(1<<h) for h in chosen for _ in range(2))
    z['rest']=(0,1,*rest)
    for a,b in [(0,1),(1,0),(1,2),(2,1)]:
        for j in range(16):
            mask=tuple(1<<chosen[t//2] if j>>t&1 else 0 for t in range(4))
            z[f'm{a}{b}_{j}']=(a,b,*mask)
    return z


def display(hs):
    return ', '.join(f'block {i} head {h}' for i,h in zip(BLOCKS,hs,strict=True))


def references():
    z={s:s for s in ('match','fixed','only10','drop10','only14','drop14','onlypair','droppair')}
    z.update({'m01_0':'fixed','m10_0':'match','m12_0':'match','m21_0':'1'})
    return z


def repeats(chosen):
    return {**{f'm01_{j}':f'give{i}h{h}' for i,h,j in zip(BLOCKS,chosen,[3,12],strict=True)},
            **{f'm10_{j}':f'drop{i}h{h}' for i,h,j in zip(BLOCKS,chosen,[3,12],strict=True)},
            'm01_0':'fixed','m10_0':'match','m12_0':'match'}


def read(part,field):
    return np.concatenate([p[field] for p in part])


def exact(obs,items):
    target=np.asarray([([15+int(z) for z in str(n*b)]+[198,0,0])[:4] for n,b in items])
    assert obs.shape[0]==len(target) and obs.shape[-1]==4
    return ((target[:,None]==obs)|(target[:,None]==0)).all(-1)


def select(raw):
    names=list(plans())
    assert list(raw['plan'])==names and raw['rows']==development()
    shared=np.stack([exact(read([v[k] for v in raw['parts']],'ids'),development())
                     for k in BACKGROUND]).all(0)
    scores=shared.sum(0)
    def rank(i,h):
        return int(scores[names.index(f'give{i}h{h}')]-scores[names.index(f'drop{i}h{h}')])
    return [max(range(14),key=lambda h:rank(i,h)) for i in BLOCKS]

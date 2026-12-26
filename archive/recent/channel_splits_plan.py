"""Matched training budgets with exclusions for digits, left operands or pairs."""
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib

from channel_fit_plan import training,grid,SEEDS,targets

COUNTS=dict(zip(range(2,10),(12,15,28,21,20,36,36,23),strict=True))
QUESTION=('tens','number','pair','before','after')
FOLDS=4


def order(*v):
    # No dependence on hash randomization, generator library or machine.
    return hashlib.sha256(repr(('multiplication 167',*v)).encode('ascii')).digest()


def unordered(r):
    n,b,d=r
    return n,min(b,d),max(b,d)


@lru_cache(None)
def sets():
    universe=sorted(set(unordered(r) for r in training()+grid()))
    assert len(universe)==527 and sum(COUNTS.values())==191
    levels=defaultdict(list)
    for r in universe:levels[r[0]].append(r)
    left={}
    pairs={}
    for a in COUNTS:
        counts=[0]*FOLDS
        group=[n for n in levels if n//10==a]
        for n in sorted(group,key=lambda n:(-len(levels[n]),order('number',n))):
            h=counts.index(min(counts))
            left[n]=h
            counts[h]+=len(levels[n])
            start=int.from_bytes(order('start',n)[:2],'big')%FOLDS
            for j,r in enumerate(sorted(levels[n],key=lambda r:order('pair',r))):
                pairs[r]=(j+start)%FOLDS
    return universe,left,pairs


def group(question,r):
    _,left,pairs=sets()
    n,b,d=r
    if question=='tens':return 'tens'
    if question=='number':return 'number'+str(left[n])
    if question=='pair':return 'pair'+str(pairs[unordered(r)])
    assert question in ('before','after')
    return 'digit'+str(b if question=='before' else d)


def folds():
    return ['tens',*[s+str(i) for s in ('number','pair') for i in range(FOLDS)],
            *['digit'+str(j) for j in range(2,10)]]


def split(key):
    if key=='tens':return training()
    allrows,_,_=sets()
    def allowed(r):
        if key.startswith('digit'):return int(key[-1]) not in r[1:]
        return group(key[:-1],r)!=key
    pool=[r for r in allrows if allowed(r)]
    chosen=[]
    for a,qty in COUNTS.items():
        possible=sorted([r for r in pool if r[0]//10==a],key=lambda r:order('train',r))
        first={r[0]:r for r in reversed(possible)}
        assert len(first)<=qty<=len(possible)
        chosen.extend(sorted(possible,key=lambda r:r!=first[r[0]])[:qty])
    assert len(set(chosen))==191 and Counter(n//10 for n,b,d in chosen)==COUNTS
    assert {n for n,b,d in chosen}=={n for n,b,d in pool}
    return sorted([n,u,v] for n,b,d in chosen for u,v in ((b,d),(d,b)))


def evaluation(key):
    questions=('before','after') if key.startswith('digit') else (key if key=='tens' else key[:-1],)
    data=grid()
    rows=[i for i,r in enumerate(data) if any(group(q,r)==key for q in questions)]
    train=split(key)
    seen_n={n for n,b,d in train}
    triples={tuple(r) for r in train}
    assert len(train)==len(triples)==382 and rows
    for i in rows:
        n,b,d=data[i]
        assert (n,b,d) not in triples and (n,d,b) not in triples
        if key.startswith('pair'):assert n in seen_n
        if key.startswith('number'):assert n not in seen_n and n//10 in {v//10 for v in seen_n}
        if key.startswith('digit'):assert not any(int(key[-1]) in r[1:] for r in train)
    return rows


def spec():
    return [(a,seed) for a in (0,1) for seed in SEEDS]

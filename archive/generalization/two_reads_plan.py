"""Five sites in the two-read intervention on three-digit left inputs."""
import random

from identity_plan import ROOT,DATA,untouched

SITES=(27,31)
BITS=('Early','Key27','Middle','Key31','Late')


def cases():
    ns=[n for n in untouched() if 3*n<1000]
    assert len(ns)==74 and ns==sorted(set(ns))
    rng=random.Random(275031)
    digits=[d for _ in range(0,len(ns),6) for d in rng.sample(range(4,10),6)]
    return [[n,d] for n,d in zip(ns,digits)]


def plan():
    # Values use zero-based indices for unmodified prompts with multiplier
    # one, two, three and d. The first five columns select input groups.
    # The next two specify V. The last flag selects the separate method.
    jobs={f'base{x}':[x]*7+[0] for x in range(4)}
    for x in range(3):
        jobs[f'sham{x}']=[x]*7+[1]
        for label,values in [('27',[3,x]),('31',[x,3]),('both',[3,3])]:
            jobs[f'ref{x}_{label}']=[x]*5+values+[0]
    for x in range(2):
        for m in range(32):
            jobs[f'p{x}_{m}']=[x+(m>>j&1) for j in range(5)]+[3,3,1]
    assert len(jobs)==80
    return jobs


def repeat():
    return {**{f'sham{x}':f'base{x}' for x in range(3)},
            **{f'p{x}_{m}':f'ref{x+int(m!=0)}_both' for x in (0,1) for m in (0,31)}}


def selector(i):
    assert 27<=i<40
    return 1 if i==27 else 2 if i<31 else 3 if i==31 else 4

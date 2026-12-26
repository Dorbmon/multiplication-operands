"""Use the same three observed leading digits and a different fourth digit."""
import random,itertools
from collections import defaultdict
from panel import directions

def digits(a):
    n,b,m,d=a
    return [n*b//100,m*b//100,n*d//100,m*d//100]

def facts(a):
    n,b,m,d=a
    return [(n,b),(m,b),(n,d),(m,d)]

def panel():
    cells=defaultdict(lambda:defaultdict(list))
    for n,b,m,d,seen in directions():
        if not seen:
            a=[n,b,m,d]
            y=digits(a)
            cells[tuple(y[:3])][y[3]].append(a)
    rng=random.Random(869193)
    out=[]
    for triplet,groups in sorted(cells.items()):
        pool={}
        for digit,rows in groups.items():
            for r in rows:pool[tuple(r)]=[c for c in rows if r[2:]!=c[2:]]
        for i,j in itertools.combinations(sorted(groups),2):
            choices=[(a,b) for a in groups[i] for b in groups[j]
                     if a[2]!=b[2] and a[3]!=b[3] and pool[tuple(a)] and pool[tuple(b)]]
            for a,b in rng.sample(choices,min(len(choices),5)):
                c=rng.choice(pool[tuple(a)])
                d=rng.choice(pool[tuple(b)])
                row=[a,b,c,d]
                assert digits(a)==digits(c) and digits(b)==digits(d)
                assert digits(a)[:3]==digits(b)[:3] and digits(a)[3]!=digits(b)[3]
                out.append(row)
    return out

ARMS=['same','whole','delete','change','control','matched','negative','additive','keep_size','digit','other','random','add_only']

"""Separate argument choice, subtotal and operation in two equal-answer sources."""
from collections import defaultdict
from itertools import product,combinations,combinations_with_replacement
from random import Random
from subtotal_plan import DATA, PREFIX, ROOT

LEVELS = dict(q25=[0,14,15,16,17],q35s=[0,12,13,14,15,16])
BASE = ["m","s","m1","s1","m2","s2"]
ARMS = ["identity","literal","m1","s1","m2","s2","delta","reverse","nuisance",
        "fixed","line","rest","rebuilt"]


def choices():
    tbl = defaultdict(list)
    for x,y,u,v in product(range(2,10),repeat=4):
        if x*y==u+v and x*y!=x+y and u*v!=u+v and not {x,y}&{u,v}:
            tbl[x*y].append([x,y,u,v])
    return tbl


def calibration():
    tbl = choices()
    rows = [[q,*a] for q in sorted(tbl) for a in tbl[q]]
    assert len(rows)==59 and len(tbl)==8
    return rows


def distinct(m,n):
    return 10<=m<100 and 10<=n<100 and m//10!=n//10 and m%10!=n%10


def cases():
    rng = Random(121314)
    table = choices()
    rows = []
    for a,b in combinations_with_replacement(range(2,10),2):
        for c in range(1,10):
            p,t = a*b+c,a+b+c
            if not distinct(p,t):
                continue
            by_q = defaultdict(list)
            for q in sorted(table):
                for h in range(1,10):
                    if h==c or not distinct(q+h,p) or not distinct(q+h,t):
                        continue
                    if q+c<10 or q+c in (p,t) or {p,t}&{a*b+h,a+b+h}:
                        continue
                    for args in table[q]:
                        if not {a,b}&set(args):
                            by_q[q].append([*args,h])
            options = [(s,t) for i,j in combinations(by_q,2)
                       for s,t in product(by_q[i],by_q[j]) if i+s[-1]!=j+t[-1]]
            if not options:
                continue
            x,y = rng.choice(options)
            rows.append([*rng.choice([(a,b),(b,a)]),c,*x,*y])
    assert len(rows)==144 and len({tuple(sorted(r[:2]))for r in rows})==20
    assert len({(*sorted(r[:2]),r[2]) for r in rows})==len(rows)
    return rows


def pair(args):
    x,y,u,v,h = args
    return [f"({x}*{y})+{h}=",f"({u}+{v})+{h}="]


def prompts(case):
    a,b,c,*d = case
    return pair([a,b,a,b,c])+pair(d[:5])+pair(d[5:])


def bank():
    return [s for _,*args in calibration() for s in pair([*args,0])]


if __name__=="__main__":
    print(len(cases()),len(calibration()),prompts(cases()[0]))

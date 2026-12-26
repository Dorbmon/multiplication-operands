"""Inputs to the crossed-source test for compound expressions."""
from itertools import combinations, permutations, product
from random import Random
from subtotal_plan import DATA, PREFIX, ROOT

LEVELS = dict(q25=[0,14,15,16,17], q35s=[0,12,13,15,16])
OPS = ["M","S"]
BACKGROUND = [(7,9),(9,9)]
SOURCES = ["Mp","Mq","Sp","Sq"]
BASE = SOURCES + ["Z63","Z81"] + ["goal_"+k for k in SOURCES]
PAIRS = list(product(OPS,repeat=2))
NAMES = ["Inner","Equals","Inner first","Equals first"]


def expressions():
    args = list(product(range(2,10),repeat=2))
    rng = Random(271205)
    both = {}
    for x in range(4,19):
        choices = [(a,b,e,f) for a,b in args for e,f in args if a*b==x==e+f
                   and a*b!=a+b and e*f!=e+f and not {a,b}&{e,f}]
        if choices:
            a,b,e,f = rng.choice(choices)
            both[x] = (f"({a}*{b})+", f"({e}+{f})+")
    assert list(both)==[8,9,10,12,14,15,16,18]
    return both


EXPRS = expressions()


def cases():
    answer = []
    for p,q in combinations(EXPRS,2):
        for c,h in permutations(range(1,10),2):
            a,b,x,y = p+c,q+c,p+h,q+h
            if min(a,b,x,y)<10 or a//10==b//10 or a%10==b%10:
                continue
            if x//10!=y//10 or {a%10,b%10}&{x%10,y%10}:
                continue
            old = [u*v+c for u,v in BACKGROUND]
            assert not {a%10,b%10}&{z%10 for z in old}
            assert not {a//10,b//10}&{z//10 for z in old}
            answer.append([p,q,c,h])
    assert len(answer)==264 and len({tuple(t[:3]) for t in answer})==92
    assert len({tuple(t[:2]) for t in answer})==24
    return answer


def prompts(case):
    p,q,c,h = case
    facts = [EXPRS[n][t] for t in range(2) for n in (p,q)]
    old = [f"({a}*{b})+{c}=" for a,b in BACKGROUND]
    out = [f+str(h)+"=" for f in facts] + old + [f+str(c)+"=" for f in facts]
    assert len(out)==len(BASE) and len(set(out))==len(out)
    return out


def assignments():
    # Each entry indexes the literal input supplying R,D then I then E.
    return [[r,i,e] for r in [4,5] for i,e in product([0,1,2,3,r],repeat=2)]


def masks():
    return [r if i==r else 6+i for r,i,e in assignments()]


if __name__=="__main__":
    print(len(cases()),EXPRS,prompts(cases()[0]))

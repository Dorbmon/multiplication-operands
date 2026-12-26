"""Four different requested strings with one fixed multiplication prompt."""
import random
from itertools import combinations
from plan import DATA, ROOT, PROMPTS
from panel import continuations

KEYS = ("q25", "q4")
SEED = 752901
EXCLUDE = {(23,4),(67,5),(13,6),(25,7),(82,4)}
AT = {"q25":20, "q4":32}
SITES = {"q25":{16:[7,8]}, "q4":{27:[9,10,12,13],31:list(range(16))}}
CORE = {"q25":{22:[0,4,6]}, "q4":{j:"all" for j in [34,36,37,38]}}
ONE = {"q25":22,"q4":37}
ORDER = (("m","b"),("m","d"),("r","b"),("r","d"))
CASES = ("n","target","m","r","edited","sham_b","sham_d")


def proposals(n,b,d):
    a,c = n*b,n*d
    assert a//100==c//100 and a//10!=c//10 and a%10!=c%10
    for e in range(2,10):
        if e in (b,d):
            continue
        values = [m for m in range(10,100) if m//10!=n//10 and m%10!=n%10
                  and m*e//100==a//100 and m*e//10 not in (a//10,c//10)
                  and m*e%10 not in (a%10,c%10,0) and (m,e) not in EXCLUDE]
        for m,r in combinations(values,2):
            if m%10!=r%10:
                continue
            q = [u*e//10*10+n*v%10 for u in (m,r) for v in (b,d)]
            assert len(set(q))==4
            if not any(y==j*k for y in q for j in (n,m,r) for k in range(1,10)):
                yield m,r,e


def rows():
    rng = random.Random(SEED)
    result = []
    for n,b,d in continuations("test"):
        if b<d:
            assert not {(n,b),(n,d)} & EXCLUDE
            choices = list(proposals(n,b,d))
            if choices:
                result.append([n,b,d,*rng.choice(choices)])
    assert len(result)==147 and len({i[0] for i in result})==43
    return result


def modes(key):
    assert key in KEYS
    return ["full","all","core","other","one"]+(["whole"] if key=="q4" else [])


def label(mode,u,v):
    return mode+"_"+u+v


def names(key):
    return list(CASES)+[label(t,u,v) for t in modes(key) for u,v in ORDER]

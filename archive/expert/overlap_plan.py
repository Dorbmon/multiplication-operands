"""Donors that match individual digits when no change to the hundreds is needed."""
import random
from collections import defaultdict

from plan import DATA, ROOT, SITE, EXPERT, grid, sample
from panel import continuations
from individual_plan import arms

STUDIES = ["different","shared","donors"]
SITES = {27:[9,10,12,13],31:list(range(16))}
SOURCES = [str(i) for i in range(5)]+["target"]


def choices():
    g = grid()
    rng = random.Random(103790)
    allowed = []
    for n,b,d in continuations("test"):
        a,t = n*b,n*d
        options = defaultdict(list)
        for m,e in g:
            p = m*e
            if m==n or e==b or p//100!=a//100 or p//10==a//10 or p%10==a%10:
                continue
            code = 4*(e==d)+2*(p//10==t//10)+(p%10==t%10)
            if code<=4:
                options[str(code)].append([m,e])
        if len(options)==5:
            donors = {k:rng.choice(options[k]) for k in SOURCES[:-1]}
            allowed.append(dict(row=[n,b,d],donors=donors))
    assert len(allowed)==215
    return allowed


def cases(study):
    assert study in STUDIES
    if study=="donors":
        return choices()
    rows = sample("test") if study=="different" else continuations("test")
    return [dict(row=list(r),donors={}) for r in rows]


def variants(study):
    """Skip, MLP origin, exceptional source, expert to switch, temporal window."""
    if study=="donors":
        return {f"{kind}_{d}":[skip,skip,d,k,"E"]
                for kind,skip,k in [("give",0,135),("replace",1,135),("whole",0,-1)]
                for d in SOURCES}
    return {k:[skip,route,1-route,e,when] for k,(skip,route,e,when) in arms().items()}


def names(study):
    return ["native","target","plain","edited"]+([str(i) for i in range(5)] if study=="donors" else [])+list(variants(study))

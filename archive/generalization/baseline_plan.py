"""Two equal totals, a third product, and two choices of the fact to subtract."""
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
import gzip
import json
import random
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"data"
sys.path.insert(0,str(ROOT.parent/"recent"))
from checkpoints import PREFIX, MODELS

READ = {"q25":16,"q35b":19}
LEVELS = {"q25":24,"q35b":32}
EXAMPLES = {(23,4),(67,5)}
FACTS = list(product(range(2,10),repeat=2))
CORNERS = list(product(range(2),repeat=3))
ORDER = [(4,6),(3,8),(8,3),(6,4)]


def variants(key):
    site = READ[key]
    levels = range(LEVELS[key]+1) if key=="q25" else range(site,site+3)
    v = {f"both{i}":[i,"RE"] for i in levels}
    v.update(right=[site+1,"R"],equals=[site+1,"E"])
    return v


def admissible():
    for a,u,b in product(range(2,10),range(1,10),range(2,10)):
        n = 10*a+u
        if (n,b) in EXAMPLES or n*b<100 or a*b<10 or u*b<10 or u*b%10==0:
            continue
        yield (n,b)


def high(t):
    n,b = t
    return (n//10,b)


def total(t):
    return t[0]*t[1]


def target(t,p):
    n,b = t
    return 10*p+n%10*b


def cases():
    endpoints,donors = defaultdict(list),defaultdict(list)
    for pair in admissible():
        endpoints[total(pair)].append(pair)
    for d in FACTS:
        donors[total(d)].append(d)
    options = {k:sorted(v) for k,v in donors.items() if len({tuple(sorted(t)) for t in v})>=2}
    assert sorted(options)==[12,16,18,24,36]
    rng = random.Random(2843530)
    out = []
    for y,rows in sorted(endpoints.items()):
        for r,s in combinations(sorted(rows),2):
            if total(high(r))==total(high(s)):
                continue
            for p,ds in sorted(options.items()):
                values = {y,target(r,p),target(s,p)}
                if len({v//10%10 for v in values})!=3:
                    continue
                usable = [q for q in ds if all(t[0]*q[1] not in values for t in (r,s))]
                pairs = [(x,z) for x,z in combinations(usable,2) if x!=z[::-1]]
                if not pairs:continue
                x,z = rng.choice(pairs)
                assert all(t[1] not in (x[1],z[1]) for t in (r,s))
                out.append((r,s,x,z))
    assert len(out)==273 and len({total(x[0]) for x in out})==47
    return out


def focus():
    return [t for t in admissible() if t[1]==4 and total(high(t))!=24]


def design():
    # Record every distinct intervention once. Use indices into the shared
    # bank for all statistical comparisons. No generation is sampled twice.
    bank,cal = {},{}
    def query(x,d,z):
        assert z in FACTS and d in FACTS
        return bank.setdefault(x+d+z,len(bank))
    def check(d,z):
        return cal.setdefault(z+d+z,len(cal))
    cells,controls = [],[]
    for row in cases():
        cells.append([query(row[i],row[2+k],high(row[j])) for i,j,k in CORNERS])
        controls.append([check(row[2+k],high(row[j])) for j,k in product(range(2),repeat=2)])
    fit = [[query(t,d,high(t)) for d in ORDER] for t in focus()]
    local = [[check(d,high(t)) for d in ORDER] for t in focus()]
    rev = [[query(t,high(t)[::-1],high(t)) for t in row[:2]] for row in cases()]
    return dict(questions=list(bank),isolated=list(cal),cells=cells,calibration=controls,
                reversal=rev,special=fit,special_cal=local)


def load(key):
    return json.loads(gzip.decompress((DATA/("baseline_"+key+".json.gz")).read_bytes()))

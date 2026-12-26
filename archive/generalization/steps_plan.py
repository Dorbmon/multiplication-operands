"""Test additive relations among value vectors with a missing multiplier."""
import gzip
import itertools
import json
import numpy as np
from notation_plan import MODELS, DATA, ROOT, development
from panel_shift import DEV

DIGITS = (1,2,3,4,6,7,8,9)
LEFT = [n for n in range(10,100) if n//10 not in DEV and n!=67]
TRIPLES = [(x,y,z,x+y-z) for x,y in itertools.combinations(DIGITS,2) for z in DIGITS
           if z not in (x,y) and x+y-z in DIGITS and x+y-z!=z]
assert len(TRIPLES)==72 and len(LEFT)==59
CONTROL = ["base","target","sham"]
CODES = [source+"_"+kind for source in ("ordinary","item") for kind in ("true","sum","scale","omit")]
HEADS = ["first","second","initial","later"]
NAMES = CONTROL+CODES+HEADS


def category(x,y,z,d):
    def both(m):
        return sorted((x%m,y%m))==sorted((z%m,d%m))
    return int(both(2))+2*int(both(5))


def roster():
    return [[n,i] for n in LEFT for i in range(len(TRIPLES))]


def sources(key):
    """Retrieve recorded single-digit values. No free generations enter the computation."""
    obs = json.loads(gzip.decompress((DATA/f"notation_{key}.json.gz").read_bytes()))
    assert obs["key"]==key and obs["dev"]==development()
    assert (obs["site"],obs["heads"])==MODELS[key]
    ordinary = np.array(obs["dev_values"])
    item = np.array(obs["bank"]["item_ascii"])
    assert ordinary.shape[:2]==(29,9) and item.shape==ordinary.shape[1:]
    return obs["meta"],dict(ordinary=ordinary.mean(0),item=item)


def transformed(bank):
    result = {}
    for k,v in bank.items():
        x,y,z,d = v[np.array(TRIPLES).T-1]
        # Only the positive control uses the target entry.
        result[k+"_true"] = d
        r = result[k+"_sum"] = x+y-z
        delta = r-v[4]
        radius = np.sqrt(np.mean([((a-v[4])**2).sum(1) for a in (x,y,z)],0))
        norms = np.linalg.norm(delta,axis=1)
        assert norms.min()>0
        result[k+"_scale"] = v[4]+delta*(radius/norms)[:,None]
        result[k+"_omit"] = (x+y)/2
    return result

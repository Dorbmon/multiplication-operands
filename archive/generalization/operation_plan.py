"""An early change of operation and a later change of arguments with equal totals."""
import gzip
from itertools import product
import json
from arrival_plan import DATA, ROOT, HEAD, PREFIX, cases, extra

LEVEL = 14
GROUP = [5,7,13]
NAMES = "AOBC"
KEYS = ["base","literal","sham"]
SCANS = ["cut"+str(j) for j in range(25)]
MASKS = ["mask"+str(j) for j in range(16)]
TESTS = ["value","key","kv","whole_late","op_late"]
SOLO = ["own","digit","operator","both"]


def sample():
    out = [(e,f,u,v,g) for e,f,u,v in product(range(2,10),repeat=4)
           for g in range(1,10) if e*f==u+v and e!=u and f!=v and 10<=e+f+g<e*f+g<u*v+g<100]
    assert len(out)==520 and len(set(z[:4] for z in out))==69
    return out


def subset():
    old = {tuple(t[3:]) for t in cases()+extra()}
    mask = [t not in old for t in sample()]
    assert sum(mask)==324
    return mask


def prompts(t):
    e,f,u,v,g = t
    return [[f"({e}*{f})+{g}=",f"({u}+{v})+{g}="],
            [f"({e}+{f})+{g}=",f"({u}*{v})+{g}="]]


def arms():
    heads = {}
    for i in HEAD:
        heads["head"+str(i)] = [[i],"RED"]
        heads["omit"+str(i)] = [[h for h in HEAD if h!=i],"RED"]
    heads["group"] = [GROUP,"RED"]
    heads["rest"] = [[h for h in HEAD if h not in GROUP],"RED"]
    for t in ["R","E","D","RE","RD","ED","RED"]:
        heads["to_"+t] = [list(HEAD),t]
    order = KEYS+SCANS+MASKS+TESTS+SOLO+list(heads)
    assert len(set(order))==len(order)==90
    return order,heads


def targets(t):
    e,f,u,v,g = t
    return (e*f+g,e+f+g,u*v+g)


def load():
    return json.loads(gzip.decompress((DATA/"operation.json.gz").read_bytes()))

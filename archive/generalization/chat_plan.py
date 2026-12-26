"""Assistant turns in the four digit-token chat models in the series study."""
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT.parent / "recent"))
from checkpoints import MODELS
from panel import sample
from plans import Edit

CHAT = ["q35s", "q35m", "g4", "q4"]
SITES = {"q35s": (15, [0, 3]), "q35m": (19, [11, 15]), "g4": (34, [8, 11]), "q4": (27, [12, 13])}
NAMES = {"q35s": "0.8B", "q35m": "4B", "g4": "Gemma 4", "q4": "Qwen4"}
INSTRUCTION = "Reply with just the integer.\n"
BITS = "ETPD"
TEMPLATES = {
    "q35s": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    "q35m": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "g4": "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
    "q4": "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
}


def layout(key):
    """Fixed tokenization of the question with the arithmetic digits left out."""
    if key == "g4":
        first = [2,105,2364,107,40654,607,1164,506,11995,236761,107]
        times = 236829
        rest = [236784,106,107,105,4368,107,100,45518,107,101]
        digits = [236771,236770,236778,236800,236812,236810,236825,236832,236828,236819]
        stop = 106
    else:
        assert key in CHAT
        first = [248045,846,198,20206,440,1066,279,7308,13,198]
        times = 9
        rest = [28,248046,198,248045,74455,198,248068,271,248069,271]
        if key == "q4":
            first = [248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198]+first
            rest = rest[:7]+[248069]
        digits = list(range(15,25))
        stop = 248046
    return first,times,rest,digits,stop


def turns(key,rows):
    first,times,rest,digits,stop = layout(key)
    def q(n,b):
        return first+[digits[n//10],digits[n%10],times,digits[b]]+rest
    def ans(n,b):
        return [digits[int(j)] for j in str(n*b)]+[stop]
    return [dict(start=q(n,b),target=q(n,d),base=ans(n,b),goal=ans(n,d)) for n,b,d in rows]


def windows(key):
    first,_,rest,_,_ = layout(key)
    r = len(first)+3
    p = r+len(rest)
    return r,p,dict(E=[r+1],T=list(range(r+2,p)),P=[p],D=[p+1,p+2,p+3])


def label(k):
    return "".join(t for j,t in enumerate(BITS) if k&(1<<j)) or "empty"


def locations(key):
    r,p,groups = windows(key)
    out = {}
    for k in range(16):
        name = label(k)
        out[name] = [i for t in BITS if t in name for i in groups[t]]
    for i in groups["T"]:
        out["at"+str(i)] = [i]
        out["skip"+str(i)] = [j for j in range(r+1,p+4) if j!=i]
    return out


def branches(key,levels,heads):
    site,pair = SITES[key]
    group = [9,10,12,13] if key=="q4" else pair
    ops = {"identity":[Edit(0,"R",src=0)],"sham":[Edit(site,"v",src=0)]}
    for j in range(levels):
        for name in ("R","v"):
            ops[name+str(j)] = [Edit(j,name)]
    ops["all"] = [Edit(j,"v") for j in range(levels)]
    ops["pair"] = [Edit(site,"v",tuple(pair))]
    ops["rest"] = [Edit(site,"v",tuple(i for i in range(heads) if i not in group))]
    if key=="q4":
        ops["four"] = [Edit(site,"v",tuple(group))]
        ops["both"] = [Edit(site,"v"),Edit(31,"v")]
        # Windows.ple_ids also changes R's token ID in the n-gram input
        # for these two arms. R0, like the other scans, changes only R.
        ops["ngram"] = [Edit(0,"R",src=0)]
        ops["both_inputs"] = [Edit(0,"R")]
    for j in range(heads):
        ops["h"+str(j)] = [Edit(site,"v",(j,))]
    for name in locations(key):
        ops["pos_"+name] = [Edit(site,"v",when=name)]
    return ops


def read(key,split):
    with gzip.open(DATA / f"chat_{key}_{split}.json.gz") as f:
        return json.load(f)

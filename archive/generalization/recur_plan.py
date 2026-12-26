"""A factorial experiment on Qwen3.5-0.8B blocks 12 and 15."""
from identity_plan import DEPTH,ALL,ROOT,DATA,rows

BITS="CHKO"
PANELS=["test","control"]
DIRECT=[k for k in range(16) if (k&3) in (0,3)]


def label(k):
    return "".join(x for j,x in enumerate(BITS) if k&(1<<j)) or "empty"


def mask(k,direct=False):
    # O chooses the block 12 residual in split trials since its outgoing R
    # is overwritten on entering block 13. Independent controls use C=H.
    v = ALL if k&8 else 0
    if direct:
        assert k in DIRECT
        v = (v&~(1<<12))|(int(bool(k&1))<<12)
    return (v&~(1<<15))|(int(bool(k&4))<<15)


def branches():
    return {**{label(k):mask(k) for k in range(16)},**{"direct_"+label(k):mask(k,True) for k in DIRECT}}


def names():
    return ["base","alt","goal","zero","full",*branches()]

"""The key, query, contextual entries, skip and later right entry at block 16."""
from identity_plan import ROOT, DATA, rows
from key_plan import PANELS

BITS = "KQCSL"
TOTAL = 1 << len(BITS)
ALL = TOTAL-1
ANCHORS = {"a_old": 0, "a_key": 1, "h_key": ALL-1, "h_old": ALL}


def label(m):
    return "".join(t for j,t in enumerate(BITS) if m & (1<<j)) or "None"


def use(m, bit):
    return int(bool(m & (1 << BITS.index(bit))))


def names():
    return ["a","h","d",*ANCHORS,*[label(t) for t in range(TOTAL)]]

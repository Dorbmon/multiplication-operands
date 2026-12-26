"""Four independently exchanged segments of the compensated subtotal test."""
from subtotal_plan import ROOT, DATA, PREFIX, KEYS, EXAMPLE, cases, strings

BITS = "IRED"
LEVELS = list(range(25))
DONORS = ("p","s")
BASE = ["base","p","s","mul","add","sum"]
SELECT = [1,2,4,8,5,9,12]


def label(k):
    return "".join(t for j,t in enumerate(BITS) if k&(1<<j)) or "none"


def tasks():
    return [(q,i) for q in DONORS for i in range(16)]


def names():
    return BASE+[q+"_"+label(i) for q,i in tasks()]


def words(row):
    qs = strings(row)
    qs["sum"] = qs["base"][:-2]+str(row[-1])+"="
    return [qs[k] for k in BASE]


def origin(q,t):
    return BASE.index(q) if t else 0


def direct(q,i):
    return ("base","mul" if q=="p" else "add","sum",q)[i&3]

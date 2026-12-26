"""Paired edits for sources with equal arithmetic and different operators."""
from channels_plan import BASE, DATA, PREFIX, ROOT, cases, prompts
from operator_plan import bank, calibration

KEY = "q35s"
LEVELS = [0,12,13,15]
ARMS = ["match","mix","v","-v","u","-u","noise","split_v","stay_v","split_u",
        "stay_u","line","rest","rebuild"]
PROBES = bank()+["(2*2)+0=","(2+2)+0="]
ROWS = cases()


def first_uses():
    used = {}
    for j,(p,q,c,h) in enumerate(ROWS):
        used.setdefault((p,q,h),j)
    assert len(used)==113
    return [used[p,q,h] for p,q,c,h in ROWS]


FIRST = first_uses()

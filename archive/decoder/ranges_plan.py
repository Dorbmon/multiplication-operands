"""Ordinary calibration equations and treatments for bounds on upper MLPs."""
from follow_plan import cases, masks, prefix
from settings import DEMO, LEVELS, TAGS, development

BRANCHES = ("Target","H7","Gain","Pair")
GAIN = 1.55
EDITS = ("None","Identity","All","Before","M20","After","First","Later",
         "Selected","Rest","Wide")


def calibration():
    omit = set(DEMO["original"]+DEMO["new"])
    rows = [[n,b]for n,b in development()if n*b>=100 and (n,b)not in omit]
    assert len(rows)==208 and not ({n for n,b in rows}&{n for n,b,d in cases()})
    return rows


def selected():
    return {str(k):entry["response"]for k,entry in masks().items()}

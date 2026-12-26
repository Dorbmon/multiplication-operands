"""Second differences of log odds, probabilities and preprojection outputs."""
from key_plan import ROOT,DATA,HEADS,SETS,rows

PANELS = ("test","control")
TEAMS = ["all","H7","H8","pair","rest","H11"]
MODES = ("odds","prob","write")
CORNERS = ("00","01","10","11")


def treatments():
    return [m+"_"+h for m in MODES for h in TEAMS]+[
        m+"_"+k for m in ("odds","write") for k in ("first","later")]


def names():
    return ["a","h","d"]+[back+"_"+corner+v for back in ("a","h") for corner in CORNERS
        for v in (["","_sham",*["_"+m for m in treatments()]] if corner in ("00","11") else [""])]


def factor_id(background,corner):
    q,k = map(int,corner)
    return 28*(background=="h")+2*q+k

"""Prior choice and comparison columns for tracing natural reads at M22."""
import numpy as np

CELL=3533
PARTS=("Skip","3533","Remainder")
VARIANTS=[str(i) for i in range(8)]+[k+str(j) for k in ("only","omit") for j in (1,2,3)]

def choose(digit):
    assert digit.shape==(10,4864)
    slopes=(np.arange(10)-4.5)@digit/82.5
    ranked=sorted(range(4864),key=lambda x:(-abs(slopes[x]),x))
    return [CELL]+[x for x in ranked if x!=CELL][:3],slopes

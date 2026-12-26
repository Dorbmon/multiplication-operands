"""Exhaustive supplier sets for M20's local cross term."""
from itertools import product

LEFT=(8,10,11)
RIGHT=(7,8)
PAIRS=list(product(range(1,8),range(1,4)))
FULL_PAIR=(7,3)
SMALL=(1,1)
MAIN=(FULL_PAIR,SMALL)
CONTROL=("direct","direct_size","left_gate","right_gate","reverse","other")
MODES=("replace","matched","start","stack")


def members(i,group):
    return [h for j,h in enumerate(group) if (i>>j)&1]


def detail(pair):
    a,b=pair
    return members(a,LEFT),members(b,RIGHT)


def key(pair):
    return str(pair[0])+str(pair[1])


def enumerate_runs():
    design={}
    for pair in product(range(8),range(4)):
        design["read"+key(pair)]=("read",*pair,"actual")
    for mode in MODES:
        for pair in PAIRS:
            design[mode+key(pair)]=(mode,*pair,"actual")
    for mode in ("replace","start"):
        design[mode+"0"]=(mode,0,0,"zero")
        for pair in MAIN:
            for control in CONTROL:
                design[mode+key(pair)+"_"+control]=(mode,*pair,control)
    return design

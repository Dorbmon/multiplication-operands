"""Interchange MLP outputs with the same current digit and correct earlier prefix."""
import numpy as np
from geometry import grid,development,product
ARMS=['recipient','donor','sham','H7','H8','pair','post16']+['M'+str(j)for j in range(16,24)]+[
    'readout','orthogonal','hold21','hold22','only22','no_attention','heads22','post20','post22']

def plan(t):
    rows=grid()
    train=development(rows)
    y=product(rows)
    size=[100,10][t]
    mapping={}
    for i in np.where(train)[0]:
        p=int(y[i]//size)
        score=(abs(y[i]-(p+.5)*size),i)
        if p not in mapping or score<mapping[p][0]:
            mapping[p]=(score,int(i))
    pairs=[[int(i),mapping[int(y[i]//size)][1]] for i in np.where(~train)[0] if int(y[i]//size) in mapping]
    assert len(set(i for i,j in pairs))==len(pairs)
    assert all(not train[i]and train[j]and y[i]//size==y[j]//size for i,j in pairs)
    return pairs

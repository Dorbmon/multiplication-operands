"""Exploratory M32 expert subsets and off-route comparisons."""
import numpy as np
CORE=(63,86,135)
ALTERNATIVES=('next',)+tuple('random'+str(i)for i in range(5))
BITS=tuple(range(16))
SEED=620971
def random_order(rowids):
    return np.stack([np.stack([np.random.default_rng([SEED,k,j]).permutation(256) for k in rowids])for j in range(5)])

def labels():
    arms=['identity']
    for d in 'AB':
        for i in BITS:
            arms.extend([d+str(i),d+'norm'+str(i)])
    for route in ALTERNATIVES:
        arms.append('base_'+route)
        for d in 'AB':
            for op in ['raw','add','adj']:
                arms.append(d+op+'_'+route)
    assert len(set(arms))==len(arms)
    return arms

"""Plan for independent assignment of two digit indices in Qwen4."""
import numpy as np

from disentangle_plan import development
from plan import DEV, grid, table, unpack

DIGITS = tuple(range(1, 9))


def design():
    n, b = np.array(grid()).T
    h = n*b//100
    keep = development()
    test = np.flatnonzero(~np.isin(n//10, list(DEV)))
    assert len(keep) == 213 and len(test) == 398
    assert not set(n[keep]).intersection(n[test]) and len(set(n[test])) == 58
    counts = np.bincount(h[keep], minlength=9)[1:]
    assert counts.tolist() == [71, 43, 27, 32, 16, 12, 11, 1]
    return test, keep, counts


def means():
    _, keep, _ = design()
    h = np.prod(grid(), axis=1)//100
    def means_for(a):
        return np.stack([a[keep[h[keep] == k]].mean(axis=0) for k in DIGITS])
    e = unpack(table("original")["obs"]["z"])
    v = unpack(table("disentangle_original")["values"], 4096)
    return means_for(e), means_for(v)

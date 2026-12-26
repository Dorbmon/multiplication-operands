"""Exact comparisons at the two last blocks in the assignment experiment."""
import numpy as np

from joint_plan import DIGITS, design
from plan import grid

SITES = ("a38", "m38", "a39", "m39")
INNER = ("convolution", "core", "gated")
BRANCHES = {"old": (0, 0), "x": (1, 0), "v": (0, 1), "both": (1, 1)}
CUTS = INNER+SITES+tuple("drop_"+k for k in SITES)
SUBSETS = tuple("mask"+str(i) for i in range(16))


def assignments():
    rows, _, _ = design()
    n, b = np.array(grid())[rows].T
    f = n*b//100
    j, c = np.nonzero(np.asarray(DIGITS)[:, None] != f)
    g = j+1
    values = n[c, None]*np.arange(1, 10)
    digits = np.where(values < 100, values//10, values//100)
    never = np.all(digits != g[:, None], axis=1)
    assert len(g) == 2786 and never.sum() == 818
    return rows, c, f[c], g, never

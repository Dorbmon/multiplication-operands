"""Branch and score conventions for follow-ups at the Qwen4 readout."""
import numpy as np

from mixed_plan import assignments
from plan import grid, pairs

OBSERVED = {"old": "same", "x": "full", "v": "base_value", "both": "value"}
ANCHORS = ("old", "mask0")
STATES = ("old", "x", "v", "mask0")
FACTORS = ("fixed", "norm", "gate", "active")
WRITES = ("m38", "a39", "m39")
PANELS = ("donors", "means")


def inputs(panel):
    assert panel in PANELS
    if panel == "means":
        rows, c, f, g, _ = assignments()
        return rows[c], f, g
    r = pairs()
    assert r.shape == (1318, 2)
    left, change = np.array(grid())[r].transpose(2, 0, 1)
    assert np.array_equal(*left.T) and np.all(change[:, 0] != change[:, 1])
    f, g = (left*change//100).T
    assert np.all(f != g)
    return r[:, 0], f, g



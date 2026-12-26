"""Order of continuation inputs and branches for Qwen4 digit assignments."""
import numpy as np
from mixed_plan import assignments, BRANCHES

ARMS = tuple(BRANCHES)


def trials():
    rows, c, f, g, never = assignments()
    # Request zero means keep the original sites and generate without an edit.
    # All assignments including these controls are independent of the output.
    idx = np.concatenate([np.arange(len(rows)), c])
    levels = np.concatenate([np.zeros(len(rows), dtype=int), g])
    assert len(idx) == len(levels) == 3184
    return rows, idx, levels

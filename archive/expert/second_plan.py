"""Bit order for interventions on all seven potential reads of the equals position."""
import numpy as np
from mixed_plan import assignments
from plan import ROOT, DATA, PROMPTS, table, grid

BITS = ["X33", "X34", "X35", "X36", "X37", "X38", "V38", "X39", "V39"]
REF = [0, 191, 320, 511]


def data(tag):
    obs = table("tail_"+tag)
    source = table("joint_"+tag)
    rows, c, f, g, never = assignments()
    assert obs["branches"] == ["old", "x", "v", "both"]
    assert obs["index"] == rows.tolist() and obs["columns"][len(rows):] == c.tolist()
    assert obs["levels"][len(rows):] == g.tolist()
    ids, z = [np.concatenate([batch[k] for batch in obs["groups"]], 1)[:, len(rows):]
              for k in ["ids", "scores"]]
    first = np.array(source["results"]["ids"])[g, g, c]
    assert np.all(ids[..., 0] == first)
    return obs["meta"], rows[c], first, g, never, ids[:, :, 1], z[:, :, 0]


def count_bits(j):
    return int(j).bit_count()


def select(matches, total_changes, total_original):
    ok = [i for i, (a, b) in enumerate(matches)
          if 100*a >= 95*total_changes and 100*b >= 99*total_original]
    assert 511 in ok
    return best(ok, matches)


def best(indices, matches):
    return int(min(indices, key=lambda i: (count_bits(i), -matches[i][0], -sum(matches[i]), i)))

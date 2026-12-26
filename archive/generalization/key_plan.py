"""Split the downstream effect of a key exchange at R."""
from identity_plan import ROOT, DATA, rows

HEADS = 14
PAIR = (7, 8)
SETS = dict(all=tuple(range(HEADS)), H7=(7,), H8=(8,), pair=PAIR,
            rest=tuple(i for i in range(HEADS) if i not in PAIR))
SETS.update({f"H{j}": (j,) for j in SETS["rest"]})
PANELS = ("screen", "test", "control")
DIRECTIONS = ("a", "h")
PARTS = ("both", "right", "others", "left", "other")


def variants():
    # The first five are controls computed from native attention.
    yield from ("old", "key", "unchanged", "first", "later")
    for group in SETS:
        for action in PARTS if group in ("all", "H7", "H8", "pair", "rest") else ["both"]:
            yield group + "_" + action


def arms():
    return ["a", "h", "d", "a_Kh", "h_Ka", "d_Ka", "d_Kh"] + [
        t+"_"+k for t in DIRECTIONS for k in variants()]

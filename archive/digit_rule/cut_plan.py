"""Substitutions before the final MLP with matched sites and residual controls."""
from transport_plan import conditions as previous

FORMULAS = ("estimate", "additive", "length", "centered", "left_wrong")
PATHS = ("after19", "both", "norm", "skip", "after20")


def conditions():
    other = previous()
    out = {name: other[name] for name in ("clean", "target", "sham", "natural", "read", "later", "identity",
                                          "hold_union", "estimate_selected", "estimate_early")}
    for f in ("additive", "adjusted", "left_wrong", "centered", "opposite"):
        out[f+"_early"] = ("later", "early", "selected", f)
    out["observed_early"] = ("later", "early", "selected", "")
    out["hold_early"] = ("all", "early", "selected", "")
    for i in (16, 17, 18):
        out["through"+str(i)] = other["estimate_early"]
    for t in ("all", "selected", "rest"):
        out["fix_"+t] = other["estimate_early"]
        out["copy_"+t] = other["later"]
    out["read_last"] = other["estimate_early"]
    for formula in FORMULAS:
        for path in PATHS:
            out[path+"_"+formula] = other["later"]
    out["no_later"] = ("none", "", "", "")
    return out

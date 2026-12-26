"""Contrasts, gate restrictions and stages after the selected channels."""
from plan_compact import SITES

INPUTS = ("full", "sum", "mixed", "size", "left", "right", "skip", "h0", "h1",
          "cut", "cut_all", "relay", "both", "factor110", "factor011", "tangent")
TRACK = ("full", "sum", "left", "right")


def settings(key):
    start, end, _, _ = SITES[key]
    upper = tuple(range(end+1, 24))
    assert len(upper) == (3 if key == "q25" else 6)
    arms = {k: dict(input=k, attention=[], mlp=[]) for k in INPUTS}
    all_sites = list(upper)
    for origin in ("full", "sum"):
        for i in upper:
            for mode in ("attention", "mlp"):
                spec = dict(input=origin, attention=[], mlp=[])
                spec[mode] = [i]
                arms[origin+"_"+mode+str(i)] = spec
        arms[origin+"_only_mlp"] = dict(input=origin, attention=all_sites, mlp=[])
        arms[origin+"_only_attention"] = dict(input=origin, attention=[], mlp=all_sites)
        for i in upper:
            arms[origin+"_only"+str(i)] = dict(input=origin, attention=all_sites,
                                                mlp=[j for j in upper if i != j])
    return arms


def stages(key):
    return ["start"]+[x+str(i) for i in range(SITES[key][1]+1, 24) for x in ("A", "M")]

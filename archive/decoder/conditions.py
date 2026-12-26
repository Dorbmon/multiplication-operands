"""Controls in the compressed calculation. Parameters fixed before scoring."""
from decode import DEFAULT, UPPER
from settings import MAIN, METHODS, BUDGETS, LEVELS


def masks():
    out = [(f"pivot{k}", "pivot", k) for k in BUDGETS]
    return out+[(s, s, MAIN) for s in METHODS if s != "pivot"]


def conditions():
    heads = tuple((i, h) for i in UPPER for h in UPPER[i])
    out = dict(base={}, raw=dict(raw=True), no_nonlinear=dict(omit=LEVELS),
               only20=dict(omit=tuple(i for i in LEVELS if i != 20)),
               drop=dict(mode="drop"), linear=dict(mode="linear"),
               none=dict(omit_heads=heads), zeros=dict(use_last=True),
               add8=dict(reads=DEFAULT+("8R",)),
               right8=dict(reads=("11T", "10U", "11U", "8R")),
               units=dict(left="digit"),
               no_left=dict(reads=("7R",)), no_input=dict(reads=()))
    for site in DEFAULT:
        out["no"+site] = dict(reads=tuple(x for x in DEFAULT if x != site))
    for i in LEVELS:
        out["noM"+str(i)] = dict(omit=(i,))
    for i, h in heads:
        out[f"noA{i}H{h}"] = dict(omit_heads=((i, h),))
    return out


def alternate(rows):
    """Cycle the right operand, preserving the input grid of the full audit."""
    return [[n, b % 9+1] for n, b in rows]

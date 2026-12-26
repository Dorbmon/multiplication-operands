"""Fixed path choices for the conditional test of the restricted program."""
from plan_compact import SITES, select
from transport_plan import FORMATS, comparison_rows
from native_plan import cases

KINDS = ("native", "transfer")
ARMS = (
    "base", "changed", "identity_base", "identity_changed",
    "sparse", "all", "free", "hold", "variance", "shared", "random0",
    "first_head", "second_head", "omit_first", "omit_last", "both", "first_mlp", "last_mlp",
    "cut_first", "cut_all", "relay", "strict", "strict_cut", "strict_first", "strict_second",
    "skip", "analytic", "fixed_norm", "drop_product", "omit_prev",
)
DENSE = ARMS[:4] + ("free", "hold")
FORMULA = ("analytic", "fixed_norm", "drop_product")
RELAY = ("relay", "strict", "strict_cut", "strict_first", "strict_second")
GEOMETRY = ("changed", "sparse", "relay", "cut_first") + FORMULA
assert len(ARMS) == len(set(ARMS)) == 30


def design(key):
    lo, hi, h, k = SITES[key]
    masks = select(key)
    rules = {}
    for name in ARMS:
        route = (h, k)
        if name in ("base", "identity_base", *FORMULA):
            route = ()
        if name in ("first_head", "strict_first"):
            route = (h,)
        if name in ("second_head", "strict_second"):
            route = (k,)
        config = rules[name] = dict(heads=list(route), live=name in DENSE, columns={})
        for i in range(lo, hi+1):
            col = "128"
            if name in (*ARMS[:4], "all"):
                col = "all"
            if name in ("variance", "shared", "random0"):
                col = name
            if name == "hold":
                col = "except"
            if (name == "omit_first" and i == lo or name == "omit_last" and i == hi or
                name == "omit_prev" and i == hi-1 or name == "first_mlp" and i != lo or
                name == "last_mlp" and i != hi or name == "skip" or name in FORMULA or
                name in ("both", "strict", "strict_cut", "strict_first", "strict_second")
                and lo < i < hi):
                col = "none"
            config["columns"][str(i)] = col
    return masks, rules

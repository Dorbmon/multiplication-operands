"""Model-free design for the frozen response and overlap controls."""
from edits import standard, cases, read_record
from factors import PROMPTS
from panel import DEV

FORMATS = {
    "original": (PROMPTS["original"], "*"),
    "fresh": (PROMPTS["fresh"], "*"),
    "times": (PROMPTS["fresh"].replace("*", "×"), "×"),
}
GROUPS = ("selected", "variance", "shared", "selected_only", "variance_only", "union")


def comparison_rows():
    panels = {"initial": cases("free"), "extra": cases("first")}
    first, second = panels.values()
    assert len(first) == 200 and len(second) == 1318
    previous = {(n, min(b, d), max(b, d)) for n, b, d in first}
    assert not previous.intersection((n, min(b, d), max(b, d)) for n, b, d in second)
    rows = first + second
    for prefix, op in FORMATS.values():
        for n, b, d in rows:
            assert n // 10 not in DEV and n * b // 100 != n * d // 100
            assert all(n * k >= 100 and f"{n}{op}{k}=" not in prefix for k in (b, d))
    return rows


def memberships(masks):
    output = {}
    for layer, mask in masks.items():
        selected, variance = set(mask["128"]), set(mask["variance"])
        assert len(selected) == len(variance)
        terms = (selected, variance, selected & variance, selected - variance,
                 variance - selected, selected | variance)
        output[layer] = {name: sorted(ids) for name, ids in zip(GROUPS, terms)}
    for name in GROUPS[:2]:
        assert sum(len(row[name]) for row in output.values()) == 128
    return output


def prior_masks(key):
    """Use only the original selection, cross-checked in edit_report.py."""
    prior = read_record("edit_" + key + "_original_free")
    masks = standard(key)
    for layer, m in masks.items():
        stored = prior["masks"][str(layer)]
        assert stored["128"] == m["128"]
        m["variance"] = stored["variance"]
    return memberships(masks)


def conditions():
    # Read mode, channel action, set, prediction. A blank field means no change.
    arms = dict(clean=("unchanged", "", "", ""), target=("unchanged", "", "", ""),
                sham=("sham", "", "", ""), natural=("natural", "", "", ""),
                read=("all", "", "", ""), later=("later", "", "", ""),
                initial=("initial", "", "", ""), identity=("all", "copy", "union", ""))
    for group in GROUPS:
        arms["hold_" + group] = ("all", "hold", group, "")
        arms["give_" + group] = ("later", "copy", group, "")
        for formula in ("estimate", "additive"):
            arms[formula + "_" + group] = ("later", "supply", group, formula)
        if group in GROUPS[:2]:
            for formula in ("adjusted", "left_wrong", "centered"):
                arms[formula + "_" + group] = ("later", "supply", group, formula)
            for formula in ("centered", "additive", "twice", "estimate"):
                arms["remove_" + formula + "_" + group] = ("all", "subtract", group, formula)
    arms["estimate_alone"] = ("none", "supply", "selected", "estimate")
    arms["estimate_last"] = ("later", "last", "selected", "estimate")
    arms["estimate_early"] = ("later", "early", "selected", "estimate")
    return arms

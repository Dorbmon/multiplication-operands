"""Arithmetic construction of the parenthesized-expression panel."""
import itertools
import random
from collections import defaultdict
from panel_shift import ROOT, DATA

PREFIX = "(6*5)+8=38\n(1+8)+3=12\n"
KEYS = ["q25", "q35s"]
SETS = ("last", "close", "delta")
CONTROL = ["base", "mul", "add", "p", "s", "last_p", "last_s", "reverse", "iso", "iso_p", "iso_s"]
SLOTS = ("last_p", "last_s", "close_p", "close_s", "delta_p", "delta_s", "reverse")
EXAMPLE = [2, 8, 1, 3, 4, 7, 5, 5]


def cases():
    mul, add = defaultdict(list), defaultdict(list)
    for a, b in itertools.product(range(2, 10), repeat=2):
        if a*b != a+b:
            mul[a*b].append((a, b))
            add[a+b].append((a, b))
    rng = random.Random(583289)
    panel = []
    for p, q, c in itertools.product(sorted(mul), sorted(set(mul) & set(add)), range(1, 10)):
        g = p+c-q
        if not (p != q and 1 <= g <= 9 and min(p+c, q+c) >= 10):
            continue
        options = []
        for x, y, z in itertools.product(mul[p], mul[q], add[q]):
            if set(x) & set(y) or set(x) & set(z) or set(y) & set(z):
                continue
            options.append([*x, c, *y, *z, g])
        if options:
            panel.append(EXAMPLE.copy() if EXAMPLE in options else rng.choice(options))
    assert len(panel) == 186 and EXAMPLE in panel
    assert len({(a*b, e*f, c) for a, b, c, e, f, u, v, g in panel}) == 186
    for a, b, c, e, f, u, v, g in panel:
        assert a*b+c == e*f+g == u+v+g
        assert e*f+c != a*b+c and e*f+c != a*f+c and e*f+c != u*v+c
        assert e*f != e+f and b != v
    return panel


def strings(row):
    a, b, c, e, f, u, v, g = row
    return dict(base=f"({a}*{b})+{c}=", mul=f"({e}*{f})+{c}=", add=f"({u}+{v})+{c}=",
                p=f"({e}*{f})+{g}=", s=f"({u}+{v})+{g}=", last_p=f"({a}*{f})+{c}=",
                last_s=f"({a}*{v})+{c}=", reverse=f"({b}*{a})+{c}=", iso=f"({a}*{b})=",
                iso_p=f"({e}*{f})=", iso_s=f"({u}+{v})=")


def sources(row):
    x = strings(row)
    return {k: x[k][:-2] if k in ["base", "mul", "add", "reverse"] else x[k]
            for k in ("base", "mul", "add", "reverse", "iso", "iso_p", "iso_s")}


def bank(rows):
    return sorted({k for row in rows for k in sources(row).values()})

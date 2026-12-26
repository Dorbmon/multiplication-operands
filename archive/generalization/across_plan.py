"""Three-digit recipients and equal-answer two-digit donors."""
from collections import defaultdict
import json
import random

from panel_shift import ROOT, DATA

SITES = dict(q25=(16, [7, 8], 20), q35s=(15, [0, 3], 19),
             q4=(27, [9, 10, 12, 13], 32))


def cases():
    original = json.loads((ROOT.parent/"extension"/"0_long.json").read_text())
    banned = {k["base"][0] for k in original["cases"]}
    assert len(original["cases"]) == 80 and len(banned) == 74
    rows = [[n, b, n*b//d, d] for n in range(100, 1000) if n not in banned
            for b in range(1, 10) for d in range(1, 10)
            if d != b and n*b % d == 0 and 10 <= n*b//d <= 99 and n*b//d not in (23, 67)]
    assert len(rows) == 1207 and len(set(r[0] for r in rows)) == 328
    assert sum(n*d >= 1000 for n, b, m, d in rows) == 757
    assert all(100 <= n*b == m*d < 1000 and b < d for n, b, m, d in rows)
    return rows


def common():
    by_left = defaultdict(list)
    for row in cases():
        by_left[row[0]].append(row)
    sample = random.Random(432603)
    return [sample.choice(by_left[k]) for k in sorted(by_left)]


def panel(key):
    assert key in SITES
    return cases()


def bank(key):
    return [list(t) for t in sorted({(m, r) for n, b, m, d in panel(key) for r in (d, b)})]


def arms(key):
    plain = ["base", "target", "identity", "long", "short", "team", "other", "same",
             "once", "later", "held"]
    return plain+(["next", "both"] if key == "q4" else ["one", "two"])


def mates(key):
    return ["team", "other", "same", "once", "later", "held"]+([] if key == "q4" else ["one", "two"])

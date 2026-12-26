"""Frozen comparisons between 1 and another source, with a third value supplied to A16."""
from collections import defaultdict
import gzip
import json

import numpy as np

from across_plan import ROOT, DATA, cases

DEPTH = 24
LABEL = {"q25":"identity", "q35s":"identity35"}
ALL = (1 << DEPTH)-1


def discovery():
    grouped = defaultdict(list)
    for n, b, m, d in cases():
        grouped[n, d].append(b)
    rows = [[n, 1, min(bs[1:]), d] for (n, d), bs in sorted(grouped.items()) if bs[0] == 1 and len(bs) > 1]
    assert len(rows) == 208 and len(set(n for n, a, h, d in rows)) == 135
    assert all(a < h < d and n*h < 1000 for n, a, h, d in rows)
    return rows


def untouched():
    banned = {n for n, b, m, d in cases()}
    original = json.loads((ROOT.parent/"extension"/"0_long.json").read_text())
    banned.update(k["base"][0] for k in original["cases"])
    ns = sorted(set(range(100, 500))-banned)
    assert len(ns) == 152
    return ns


def rows(which):
    if which == "screen":
        return discovery()
    if which == "test":
        return [[n, 1, 2, d] for n in untouched() for d in range(3, 10)]
    assert which == "control"
    return [[n, 2, 3, d] for n in untouched() for d in range(4, 10)]


def hypotheses(which, chosen=None):
    # Bit i set means block i receives the second original.
    masks = {"first": 0, "second": ALL}
    for i in range(DEPTH) if which == "screen" else [chosen]:
        masks["only"+str(i)] = 1 << i
        masks["omit"+str(i)] = ALL ^ (1 << i)
    if which == "screen":
        for i in range(1, DEPTH):
            masks["before"+str(i)] = (1 << i)-1
            masks["after"+str(i)] = ALL ^ ((1 << i)-1)
    return masks


def values(which, key="q25"):
    return json.loads(gzip.decompress((DATA/(LABEL[key]+"_"+which+".json.gz")).read_bytes()))


def outputs(obj):
    result = {}
    digits = obj["meta"]["digits"]
    nl = obj["meta"]["nl"][0]
    for j, k in enumerate(obj["names"]):
        out = np.concatenate([item["ids"][j] for item in obj["data"]])
        nums = []
        for seq in out.tolist():
            numeric = seq[:seq.index(nl)] if nl in seq else []
            if len(numeric) in [3, 4] and numeric[0] != digits[0] and all(t in digits for t in numeric):
                nums.append(int("".join(str(digits.index(t)) for t in numeric)))
            else:
                nums.append(-1)
        result[k] = np.asarray(nums)
    return result


def ranking(item):
    out = outputs(item)
    n, a, h, d = np.array(item["cases"]).T

    def value(k):
        return int((out[k] == n*d).sum())-int((out[k] == n*a).sum())
    a0, h0 = value("first"), value("second")
    return [value("only"+str(i))-a0+h0-value("omit"+str(i)) for i in range(DEPTH)]


def select(key="q25"):
    return int(np.argmax(ranking(values("screen", key))))

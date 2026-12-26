"""Contrasts separating the preceding input from its mathematical answer."""
import random

import numpy as np

from plan import grid, new_pairs, pairs


def arguments():
    """Choose one matched source pair per undirected contrast, then reverse."""
    lookup = {row: i for i, row in enumerate(grid())}
    rng = random.Random(3812026)
    rows = []
    support = 0
    for j, (n, b, d) in enumerate(new_pairs()):
        valid = []
        for m in range(10, 100):
            val = m*d
            if val % b or val//100 in {n*b//100, n*d//100}:
                continue
            p = val//b
            if n//10 in (m//10, p//10) or n % 10 in (m % 10, p % 10):
                continue
            if all((t, r) in lookup for t in (m, p) for r in (b, d)):
                valid.append((m, p))
        support += len(valid)
        if valid:
            m, p = rng.choice(valid)
            assert m*d == p*b and len({m, n, p}) == 3
            for off, (u, v, c, e) in enumerate(((m, p, b, d), (p, m, d, b))):
                rows.append([2*j+off, lookup[u, e], lookup[v, c], lookup[u, c], lookup[v, e]])
    assert len(rows) == 762 and support == 2251
    a, md, pb, mb, pd = np.asarray(rows).T
    assert (md[::2] == pb[1::2]).all() and (mb[::2] == pd[1::2]).all()
    facts = np.array(grid())
    result = facts.prod(1)
    assert (result[md] == result[pb]).all()
    i, j = pairs()[a].T
    assert (facts[i, 1] == facts[pb, 1]).all() and (facts[j, 1] == facts[md, 1]).all()
    return rows


def bank():
    lookup = {row: i for i, row in enumerate(grid())}
    return [[lookup[n, d] for n in (*range(50, 60), *range(80, 90)) if n != 82] for d in range(2, 10)]


def interventions(order):
    simple = dict(same=dict(base=True), full={}, native_lag=dict(base=True, source="d"),
                  swap_lag=dict(source="d"))
    for pt in ("q", "k", "v", "qk", "qv", "kv"):
        simple[pt] = dict(source="d", part=pt)
    for k in (1, 2, 4, 8):
        simple["keep" + str(k)] = dict(source="d", keep=order[:k])
        simple["omit" + str(k)] = dict(source="d", keep=order[k:])
        simple["v" + str(k)] = dict(source="d", columns=order[:k])
    for mode in ("native", "explicit"):
        for part in ("total", "memory", "local", "value"):
            key = mode + "_" + part
            simple[key] = dict(formula=key)
    for label, anchor in (("mean_b", "b"), ("mean_d", "d")):
        simple[label] = dict(source=label)
        simple["base_" + label] = dict(source=label, base=True)
    matched = dict(full={}, same=dict(base=True), lag=dict(source="d"))
    for label in ("md", "pb", "mb", "pd"):
        matched[label] = dict(source=label)
        if label in ("md", "pb"):
            matched["base_" + label] = dict(source=label, base=True)
            matched["qk_" + label] = dict(source=label, part="qk")
            matched["v_" + label] = dict(source=label, part="v")
            matched["two_" + label] = dict(source=label, keep=order[:2])
    return simple, matched

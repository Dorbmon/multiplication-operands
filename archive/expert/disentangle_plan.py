"""Two independent source factors and additive projections for the late value read."""
import random
import numpy as np
from plan import DEV, grid, pairs, table

SEEDS = (514, 392, 90023, 8490, 183)
REMOVE = {(25, 7), (82, 4)}
FACTORS = ("fb", "fd", "gb", "gd")


def matched():
    rng = random.Random(32138)
    lookup = {u: i for i, u in enumerate(grid()) if u not in REMOVE}
    rows = []
    for n, b in lookup:
        if n//10 in DEV:
            continue
        for d in range(b+1, 10):
            f, g = n*b//100, n*d//100
            if (n, d) not in lookup or f == g:
                continue
            choices = []
            for q in (f, g):
                candidates = []
                for p in range(q*100, (q+1)*100):
                    j, k = p//b, p//d
                    if p%b or p%d or (j, b) not in lookup or (k, d) not in lookup:
                        continue
                    if n//10 in (j//10, k//10) or n%10 in (j%10, k%10):
                        continue
                    candidates.append([lookup[j, b], lookup[k, d]])
                choices.append(candidates)
            if all(choices):
                lo, hi = map(rng.choice, choices)
                a, c = lookup[n, b], lookup[n, d]
                rows.extend([[a, c, *lo, *hi], [c, a, *hi[::-1], *lo[::-1]]])
    raw = np.asarray(rows)
    assert raw.shape == (494, 6)
    assert all(len(set(z)) == 6 for z in rows)
    assert np.array_equal(raw[1::2], raw[::2, [1, 0, 5, 4, 3, 2]])
    return raw


def combined():
    lookup = {tuple(t): i for i, t in enumerate(pairs().tolist())}
    common = pairs().tolist()
    matches = matched()
    pos = []
    for a, b in matches[:, :2].tolist():
        if (a, b) not in lookup:
            lookup[a, b] = len(common)
            common.append([a, b])
        pos.append(lookup[a, b])
    return np.asarray(common), np.asarray(pos)


def development():
    return np.asarray([i for i, t in enumerate(grid()) if t[0]//10 in DEV and t not in REMOVE])


def maps(z):
    """Use only development activations for a balanced coefficient basis."""
    x = np.asarray(z, dtype=float)
    left, digit = np.array(grid())[development()].T
    result = left*digit//100
    assert x.shape == (len(left), 4096)
    classes = [np.unique(a, return_inverse=True) for a in (left, digit, result)]
    assert classes[1][0].tolist() == list(range(2, 10))
    assert classes[2][0].tolist() == list(range(1, 9))
    # Omit the first level of each of the two effects. All left columns
    # are included. Add back the zero rows before centering the effects.
    columns = [np.eye(len(c))[inv] for c, inv in classes]
    design = np.hstack([columns[0], columns[1][:, 1:], columns[2][:, 1:]])
    assert np.linalg.matrix_rank(design) == design.shape[1]
    params = np.linalg.lstsq(design, x, rcond=None)[0]
    assert np.max(abs(design.T@(design@params-x))) < 1e-7
    def center(h):
        return h-h.mean(0)
    def axes(matrix):
        _, s, vt = np.linalg.svd(matrix, full_matrices=False)
        assert s[6] > s[0]*1e-9
        return vt[:7].T
    coefficients = {}
    basis = {}
    for i, code in enumerate(("b", "h")):
        offset = len(classes[0][0])+7*i
        values = center(np.vstack([np.zeros((1, x.shape[1])), params[offset:offset+7]]))
        c = columns[i+1]
        raw = center((c.T@x)/c.sum(0)[:, None])
        coefficients[code] = values
        basis[code], basis["mean_"+code] = axes(values), axes(raw)
    for source, other in (("b", "h"), ("h", "b")):
        q, p = basis[source], basis[other]
        basis["pure_"+source] = axes((q-p@(p.T@q)).T)
        assert np.abs(basis["pure_"+source].T@p).max() < 1.e-9
    basis["pc"] = axes(center(x))
    for i, seed in enumerate(SEEDS):
        basis["random"+str(i)] = np.linalg.qr(np.random.default_rng(seed).standard_normal((4096, 7)))[0]
    assert all(np.allclose(a.T@a, np.eye(7)) for a in basis.values())
    return basis, coefficients


def test_plans():
    plans = dict(same=dict(base=True), full={}, value=dict(source="d", part="v"),
                 base_value=dict(base=True, source="d", part="v"))
    for k in ("b", "h", "pure_b", "pure_h", "mean_b", "mean_h", "pc",
              *("random"+str(i) for i in range(len(SEEDS))), "coef_b", "coef_h"):
        for mode in ("give", "size", "omit", "base"):
            if mode == "base" and k not in ("b", "h", "coef_b", "coef_h"):
                continue
            if mode == "omit" and (k.startswith("coef") or k.startswith("random")):
                continue
            plans[mode+"_"+k] = dict(source=mode+"_"+k, part="v", base=mode == "base")
    return plans


def source_plans(first):
    plans = dict(same=dict(base=True), full={}, value=dict(source="d", part="v"),
                 base_value=dict(base=True, source="d", part="v"))
    for src in FACTORS:
        plans[src] = dict(source=src, part="v")
        plans["qkv_"+src] = dict(source=src)
        plans["one_"+src] = dict(source=src, columns=[first])
        plans["base_"+src] = dict(base=True, source=src, part="v")
        plans["expert_"+src] = dict(expert=src)
        plans["both_"+src] = dict(expert=src, source="d", part="v")
    return plans

"""Finite-domain tests of numeric hypotheses for the centered channel response."""
import base64
import itertools
import json
import sys

import numpy as np

from edits import read_record
from factors import BACKGROUNDS, DATA, PROMPTS, ROOT, SITES, TRAIN, Rule, grid, name
from transport_plan import FORMATS, comparison_rows, prior_masks

N = np.arange(10, 100)[:, None]
B = np.arange(1, 10)[None, :]
P = N * B
DEGREES = (1, 2, 4, 6, 8)
TEST = np.asarray(grid())
X, Y = (TEST - [10, 1]).T
LABELS = P[X, Y]
LONG = LABELS >= 100
PAIRS = np.where((LABELS[:, None] == LABELS[None, :]) & LONG[:, None] &
                 (X[:, None] < X[None, :]))
TARGET = np.array([int(str(q)[0]) for q in LABELS])
assert not np.any(TRAIN[X]) and len(X) == 539 and LONG.sum() == 398


def centered(t, train=TRAIN):
    """Subtract training row and column main effects without inspecting test rows."""
    col = t[train].mean(axis=0, keepdims=True)
    return (t-col) - (t-col).mean(axis=1, keepdims=True)


def candidates():
    """All design matrices are fixed functions of the two numbers."""
    def powers(a, count=4):
        return [a**j for j in range(1, count+1)]

    def stack(items):
        return np.stack(items, axis=2)

    for q in DEGREES:
        yield "product" + str(q), stack(powers(P/1000, q))
    for q in (2, 4):
        columns = [(i, j, (N/100)**i * (B/10)**j)
                   for i, j in itertools.product(range(1, q+1), repeat=2)]
        yield "tensor" + str(q), stack([v for i, j, v in columns])
        if q == 4:
            yield "distinct", stack([v for i, j, v in columns if i != j])
    for q in (1, 2, 4):
        yield "left" + str(q), stack([(N/100)**i * (B == b)
                                       for i in range(1, q+1) for b in range(1, 10)])
    t, u = (N//10)*B, (N % 10)*B
    yield "tens", stack(powers(t/100))
    yield "units", stack(powers(u/100))
    yield "separate", stack(powers(t/100) + powers(u/100))
    yield "carry", (u//10)[:, :, None]
    yield "tens_carry", stack(powers(t/100) + [u//10])
    yield "sum", stack(powers((N + 10*B)/200))
    yield "reverse", stack(powers(N*(10-B)/1000))
    yield "hundreds", np.eye(9)[P//100]
    yield "leading", np.eye(10)[np.where(P < 100, P//10, P//100)]
    for q in (2, 4):
        yield "harmonic" + str(q), stack([fn(2*np.pi*P*i/1000)
                                          for i in range(1, q+1) for fn in (np.sin, np.cos)])


def random_forms():
    rng = np.random.default_rng(54138)
    seen = {tuple(B[0])}
    while len(seen) <= 128:
        q = tuple(rng.permutation(B[0]))
        if q in seen:
            continue
        seen.add(q)
        yield np.stack([(N*np.array(q)/1000)**j for j in range(1, 5)], axis=2)


def fit(a, k):
    x = centered(a)
    w, _, rank, singular = np.linalg.lstsq(x[TRAIN].reshape(270, -1),
                                          k[TRAIN].reshape(270, -1), rcond=1e-10)
    est = x @ w
    assert np.allclose(est[TRAIN].mean(0), 0, atol=1.e-6)
    assert np.allclose(est.mean(1), 0, atol=1.e-6)
    return est, int(rank), float(singular[0]/singular[rank-1])


def terms(rule, ids):
    value = sum(g[:, ids][:, None] * u[:, ids][None] for g, u in rule.pairs)
    raw = sum(g[:, ids][:, None] * u[:, ids][None] for g, u in rule.rawpairs)
    assert np.allclose(centered(raw), value)
    assert np.allclose(value @ rule.w[:, ids].T, rule.score(ids))
    return value, raw


def right_spaces(k):
    """Compression of individual responses across the nine multipliers."""
    def transform(x):
        return x.transpose(0, 2, 1).reshape(-1, 9)
    z = transform(k[TRAIN])
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    assert s[-1] < 1e-8*s[0]
    for q in range(1, 9):
        estimate = transform(k) @ vt[:q].T @ vt[:q]
        yield "rank" + str(q), estimate.reshape(len(k), -1, 9).transpose(0, 2, 1)
    assert np.allclose(transform(k), estimate)
    for q in (1, 2, 4):
        # The categorical-left polynomial-right fit allows one
        # independent polynomial per left operand. Evaluate descriptively.
        x = np.array([(B[0]/10)**i for i in range(1, q+1)])
        base, _ = np.linalg.qr((x - x.mean(1)[:, None]).T)
        estimate = transform(k) @ base @ base.T
        yield "right" + str(q), estimate.reshape(len(k), -1, 9).transpose(0, 2, 1)


def explained(target, predicted):
    return float(1. - np.square(predicted-target).sum()/np.square(target).sum())


def geometry(k, estimate, add, weight):
    true = k @ weight.T
    pred = estimate @ weight.T
    a = add[X, Y]
    x, y = true[X, Y], pred[X, Y]
    z, v = k[X, Y], estimate[X, Y]
    winner = (a+y).argmax(1)
    ref = (a+x).argmax(1)
    result = dict(hits=int(np.sum((winner == TARGET) & LONG)),
                  short=int(np.sum((winner == TARGET) & ~LONG)),
                  agreement=int(np.sum((winner == ref) & LONG)))
    for label, mask in (("all", slice(None)), ("long", LONG)):
        result[label] = dict(channels=explained(z[mask], v[mask]), scores=explained(x[mask], y[mask]))
    i, j = PAIRS
    result["same"] = dict(channels=explained(z[i]-z[j], v[i]-v[j]),
                          scores=explained(x[i]-x[j], y[i]-y[j]))
    result["training"] = dict(channels=explained(k[TRAIN], estimate[TRAIN]),
                              scores=explained(true[TRAIN], pred[TRAIN]))
    result["grid"] = dict(channels=explained(k, estimate), scores=explained(true, pred))
    return result


def read_actual(key, fmt, rule, ids, k, raw):
    """Use the observed response to a mean read at the original checkpoint."""
    assert np.array_equal(ids, rule.selection()[:128])
    sets = prior_masks(key)
    data = read_record("transport_" + key + "_" + fmt)
    assert data["cases"] == comparison_rows()
    n, b, d = np.asarray(data["cases"]).T - np.array([10, 1, 1])[:, None]
    assert not np.any(TRAIN[n])
    obs = np.empty((len(n), len(ids)))
    base = np.empty((9, len(ids)))
    for i, group in sets.items():
        union = group["union"]
        loc = [(j, union.index(rule.block(t)[1])) for j, t in enumerate(ids) if rule.block(t)[0] == i]
        if not loc:
            continue
        chosen, src = np.array(loc).T
        assert set(np.array(union)[src]) == set(group["selected"])
        records = [np.frombuffer(base64.b64decode(q["channels"][str(i)]), dtype="<f4")
                   for q in data["parts"]]
        obs[:, chosen] = np.concatenate(records).reshape(len(n), -1)[:, src]
        base[:, chosen] = np.asarray(data["right"][str(i)])[:, src]
    additive = base + raw[TRAIN].mean(0)
    shift = additive[d] - additive[b]
    assert np.allclose(shift + k[n, d] - k[n, b], base[d] - base[b] + raw[n, d] - raw[n, b])

    def apply(estimate):
        fit = shift + estimate[n, d] - estimate[n, b]
        resid = obs-shift
        return dict(actual=explained(obs, fit), adjusted=explained(resid, fit-shift),
                    initial=explained(obs[:200], fit[:200]), extra=explained(obs[200:], fit[200:]))
    return apply


def experiment(label, key, ids, present):
    r = Rule(label)
    k, raw = terms(r, ids)
    w = r.w[:, ids]
    actual = {fmt: read_actual(key, fmt, r, ids, k, raw) for fmt in present}
    fits = {}
    def record(title, pred):
        out = fits[title] = geometry(k, pred, r.add, w)
        if actual:
            out["actual"] = {fmt: evaluate(pred) for fmt, evaluate in actual.items()}

    record("none", k*0.)
    record("exact", k)
    for title, basis in candidates():
        pred, rank, cond = fit(basis, k)
        record(title, pred)
        fits[title].update(rank=rank, condition=cond)
    for title, pred in right_spaces(k):
        record(title, pred)
    # An independent identity for the first-degree centered product.
    basis = (N-N[TRAIN].mean())*(B-B.mean())
    assert np.allclose(centered(P[:, :, None])[:, :, 0], basis)
    direct = np.einsum("ab,abt->t", basis[TRAIN], k[TRAIN])/np.square(basis[TRAIN]).sum()
    assert np.allclose(basis[:, :, None]*direct, fit(P[:, :, None], k)[0])

    permutations = []
    for mat in random_forms():
        pred, rank, _ = fit(mat, k)
        assert rank == 4
        z = geometry(k, pred, r.add, w)
        permutations.append([z["long"]["channels"], z["long"]["scores"], z["hits"]])
    original = fits["product4"]
    arm = [original["long"]["channels"], original["long"]["scores"], original["hits"]]
    return dict(fits=fits, pairs=len(PAIRS[0]), null=dict(n=len(permutations),
                min=np.min(permutations, axis=0).tolist(), median=np.median(permutations, axis=0).tolist(),
                max=np.max(permutations, axis=0).tolist(), at_least=np.sum(np.array(permutations) >= arm, axis=0).tolist()))


def main(partial=False):
    report = {}
    for key in SITES:
        start = name(key, "original", "small")
        if partial and not (DATA/(start+".npz")).exists():
            continue
        ids = Rule(start).selection()[:128]
        for p, bg in itertools.product(PROMPTS, BACKGROUNDS):
            label = name(key, p, bg)
            if partial and not (DATA/(label+".npz")).exists():
                continue
            present = [t for t in FORMATS if not partial or (DATA/f"transport_{key}_{t}.json.gz").exists()]
            out = report[label] = experiment(label, key, ids, present if label == start else [])
            print(label, "same", out["pairs"], "permutations", out["null"]["at_least"])
            if label == start:
                for code, x in out["fits"].items():
                    print(code, *[round(x[w][z], 3) for w in ["long", "same"] for z in ["channels", "scores"]],
                          x["hits"], [round(q["actual"], 3) for q in x.get("actual", {}).values()])
    if not partial:
        from algebra_tables import render
        render(report)
    (ROOT / "algebra_results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)

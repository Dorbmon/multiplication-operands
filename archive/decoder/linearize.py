"""Derive the analytic MLP background and compare selected nonlinear responses."""
import argparse
import time

import numpy as np
import torch

import extract
import validate
from build import decode, save
from decode import Decoder, rms, silu
from nonlinear import (BUDGET, BUDGETS, LAYERS, METHODS, Response, controls, derivative,
                       load, names, residual)
from settings import DATA, RANDOM, TAGS, development, snapshot, test, write


class Record(Decoder):
    """Measure normalized MLP inputs along reference greedy trajectories."""
    def __init__(self, w):
        super().__init__(w)
        self.values = {i: [] for i in LAYERS}

    def mlp(self, i, x, t, *args):
        self.values[i].append(rms(x, self.w["mnorm"+str(i)]))
        return super().mlp(i, x, t, *args)


def pack_layer(w, k, xs, rng):
    g, u, d = (w[s+k] for s in ("gate", "up", "down"))
    means = {}
    activity = np.zeros(len(d))
    remains = np.zeros(len(d))
    norm = np.linalg.norm(d, axis=1)
    errors = []
    add = lambda s, a: means.setdefault(s, []).append(a)
    for t, x in enumerate(xs):
        m = x.mean(0)
        g0, u0 = m@g, m@u
        a, b = x@g, x@u
        y = silu(a)*b
        base = silu(g0)*u0
        parts = residual(a, b, g0, u0)
        linear = (a-g0)*(derivative(g0)*u0)+(b-u0)*silu(g0)
        change = parts["gate"]+parts["cross"]
        exact = y-base-linear-change
        jac = (g*(derivative(g0)*u0)+u*silu(g0))@d
        approx = (x-m)@jac + (change-change.mean(0))@d
        truth = (y-y.mean(0))@d
        # Independent central directional differences on synthetic directions.
        direction = rng.normal(size=(8, len(m)))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        h = 1.e-4
        probe = lambda v: (silu(v@g)*(v@u))@d
        delta = (probe(m+h*direction)-probe(m-h*direction))/(2*h)
        err = np.max(np.abs(exact))
        err2 = np.linalg.norm(approx-truth)/np.linalg.norm(truth)
        err3 = np.linalg.norm(delta-direction@jac)/np.linalg.norm(delta)
        assert err < 1.e-8 and err2 < 1.e-9 and err3 < 1.e-6, (err, err2, err3)
        errors.append([err, err2, err3])
        activity += np.sum((y-y.mean(0))**2, axis=0)
        remains += np.sum((change-change.mean(0))**2, axis=0)
        for s, val in (("input", m), ("mean", y.mean(0)@d), ("point", base@d),
                       ("jac", jac), ("g0", g0), ("u0", u0)):
            add(s, val)
        for s, v in parts.items():
            add("avg_"+s, v.mean(0))
    return ({s: np.stack(v) for s, v in means.items()},
            dict(change=activity*norm**2, response=remains*norm**2), errors)


def derive(w, data):
    weights = {s+str(i): w[s+str(i)] for i in LAYERS for s in ("gate", "up", "down", "mnorm")}
    dev = development()
    net = Record({**data, **weights})
    y, z, _ = decode(net, dev)
    prev = snapshot("selection")
    assert dev == prev["rows"] and y.tolist() == prev["dev_ids"]
    assert np.allclose(z, prev["dev_logits"], rtol=0., atol=1.e-8)
    fixed, ranks, audit = {}, {}, {}
    rng = np.random.default_rng(265814)
    random = [np.random.default_rng(s) for s in RANDOM]
    for i in LAYERS:
        k = str(i)
        params, metrics, check = pack_layer(w, k, net.values[i], rng)
        order = {s: np.argsort(-a, kind="stable") for s, a in metrics.items()}
        order["pivot"] = np.asarray(prev["order"][k]["pivot"])
        for j, r in enumerate(random):
            order["random"+str(j)] = r.permutation(4864)
        assert order["change"][:128].tolist() == prev["order"][k]["norm"]
        for j in range(3):
            s = "random"+str(j)
            assert order[s][:128].tolist() == prev["order"][k][s]
        scores = metrics["response"]
        fixed[i] = params
        ranks[i] = order
        audit[k] = dict(
            order={key: v[:max(BUDGETS) if key == "response" else BUDGET].tolist()
                   for key, v in order.items()}, errors=check,
            fraction={str(c): float(scores[order["response"][:c]].sum()/scores.sum()) for c in BUDGETS})
        print("built", k, np.max(check, axis=0), order["response"][:5], time.ctime(), flush=True)
    return fixed, ranks, audit


def select(w, fixed, ranks, size=BUDGET, method="response"):
    out = dict(derivatives=np.array(1))
    for i in LAYERS:
        k = str(i)
        cols = np.sort(ranks[i][method][:size])
        for label, val in fixed[i].items():
            out[label+k] = val if val.shape[-1] != 4864 else np.ascontiguousarray(val[:, cols])
        out["channels"+k] = cols
        out["mnorm"+k] = w["mnorm"+k]
        out["gate"+k] = np.ascontiguousarray(w["gate"+k][:, cols])
        out["up"+k] = np.ascontiguousarray(w["up"+k][:, cols])
        out["down"+k] = w["down"+k][cols]
    return out


def precise(net, w, rows):
    """Expand the active and background terms independently, without folding."""
    class Direct(Response):
        def mlp(self, i, x, t, *args):
            k = str(i)
            up = rms(x, w["mnorm"+k])
            a, b = up@w["gate"+k], up@w["up"+k]
            dev = self.w["input"+k][t]
            g0, u0 = dev@w["gate"+k], dev@w["up"+k]
            y = (a-g0)*(u0*derivative(g0)) + silu(g0)*(b-u0)
            idx = self.w["channels"+k]
            mean = self.w["avg_gate"+k][t]+self.w["avg_cross"+k][t]
            y[:, idx] = silu(a[:, idx])*b[:, idx]-(silu(g0)*u0)[idx]-mean
            return self.w["mean"+k][t]+y@w["down"+k]
    ids, values, _ = decode(net, rows)
    y, z, _ = decode(Direct(net.w), rows)
    err = float(np.abs(z-values).max())
    assert np.array_equal(y, ids) and err < 1.e-8, err
    return err


def quantized(primary):
    return {name: a.astype(np.float16 if name.startswith("jac") else np.float32)
            if a.dtype.kind == "f" else a for name, a in primary.items()}


def evaluate(tag, rows, data, w, weight_file, fixed, ranks, primary, trial):
    net = Response({**data, **primary})
    output = dict(rows=rows, tests={}, tag=tag)
    output["direct_error"] = precise(net, w, rows[:13] if trial else rows)
    y, z, vectors = decode(net, rows)
    output.update(ids=y.tolist(), scores=z.tolist())
    if not trial:
        output["vocab"] = validate.vocabulary(weight_file, data["digit"], vectors, z).tolist()
        small = load(source=DATA/("decoder_"+tag+".npz"))
    else:
        small = Response({**data, **{k: v.astype(float) if v.dtype.kind == "f" else v
                                    for k, v in quantized(primary).items()}})
    yp, zp, _ = decode(small, rows)
    output.update(packed=yp.tolist(), packed_scores=zp.tolist())
    print(tag, "verified", output["direct_error"], "rounded changes", int((yp != y).sum()),
          time.ctime(), flush=True)
    # All choices depend on original development equations only.
    def run(name, obj, **kw):
        ids, scores = obj.generate(*np.array(rows).T, **kw)
        assert np.isfinite(scores).all()
        output["tests"][name] = ids.tolist()
        print(tag, name, time.ctime(), flush=True)
    for count in ([0, 128, 1024] if trial else BUDGETS):
        run("size"+str(count), Response({**data, **select(w, fixed, ranks, count)}))
    for method in METHODS:
        run(method, Response({**data, **select(w, fixed, ranks, method=method)}))
    for label, params in controls().items():
        run(label, net, **params)
    assert output["tests"]["size128"] == output["ids"]
    if not trial:
        assert names() == list(output["tests"])
        write("nonlinear_"+tag, output)


def main(trial=False):
    torch.set_num_threads(1)
    w, file = extract.weights()
    data, _ = extract.pack(w, extract.load_bank("original"))
    fixed, ranks, audit = derive(w, data)
    primary = select(w, fixed, ranks)
    if not trial:
        write("derivation", dict(dev=development(), checks=audit))
        save(DATA/"derivatives.npz", quantized(primary))
    for tag in TAGS:
        data, _ = extract.pack(w, extract.load_bank(tag))
        evaluate(tag, test()[::84] if trial else test(), data, w, file, fixed, ranks, primary, trial)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    main(p.parse_args().pilot)

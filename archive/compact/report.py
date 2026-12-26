"""Offline verification, analytic ablations and metrics for the reduced recurrence."""
import base64
import itertools
import json
import sys

import numpy as np

from plan_compact import (BACKGROUNDS, DATA, PROMPTS, ROOT, SITES, TRAIN, coordinates,
                          grid, name, read, select)
from program import load
from design import ALL
from scoring import load as source
from algebra import centered, explained

CASES = np.asarray(ALL)
N, B = CASES.T
G = set(map(tuple, grid()))
TEST = np.array([tuple(v) in G for v in CASES])
LONG = TEST & (N*B >= 100)
SHORT = TEST & ~LONG
PAIR = np.where(((N*B)[:, None] == (N*B)[None, :]) & LONG[:, None] & LONG[None, :]
                & (N[:, None] < N[None, :]))
TRUTH = np.array([int(str(i*j)[0]) for i, j in CASES])
assert TEST.sum() == 539 and LONG.sum() == 398 and len(PAIR[0]) == 185
assert np.array_equal(CASES[TEST], grid()) and not TRAIN[N[TEST]-10].any()


def count(v):
    return int(np.count_nonzero(v))


def unpack(text):
    y = np.frombuffer(base64.b64decode(text, validate=True), dtype="<f4").reshape(810, 128)
    assert np.isfinite(y).all()
    return y.astype(float)


def stats(pred, ref, ordinary):
    yes = pred == TRUTH
    other = ref == TRUTH
    u, v = PAIR
    return dict(all=count(yes), hit=count(yes & LONG), short=count(yes & SHORT),
                match=count((pred == ref) & LONG), agree=count((pred == ordinary) & LONG),
                both=count(yes[u] & yes[v]), tied=count(pred[u] == pred[v]),
                win=count(yes & LONG & ~other), loss=count(~yes & LONG & other),
                nondigit=count((pred < 0) & LONG))


def interventions(c, masks):
    """Ablate one connection while preserving all other paths out of its source."""
    first, last = c.layers[0], c.layers[-1]
    middle = c.layers[1:-1]
    yield "full", {}
    yield "left", dict(heads=())
    yield "right", dict(left=False)
    yield "h0", dict(heads=(0,))
    yield "h1", dict(heads=(1,))
    yield "bias", dict(left=False, heads=())
    yield "skip", dict(omit=c.layers)
    yield "noskip", dict(omit_skip=True)
    yield "cut", dict(cut=True)
    yield "cut_all", dict(cut_all=True)
    yield "first", dict(omit=c.layers[1:])
    yield "last", dict(omit=c.layers[:-1])
    yield "both", dict(omit=middle)
    yield "both_cut", dict(omit=middle, cut=True)
    yield "relay", dict(through_first=True)
    yield "strict", dict(omit=middle, through_first=True)
    yield "strict_cut", dict(omit=middle, through_first=True, cut=True)
    for i in c.layers:
        yield "omit"+str(i), dict(omit=(i,))
    for subset in ("shared", "selected_only"):
        flag = np.array([j in masks[subset][i] for i, j in c.keys])
        yield subset, dict(channel_mask=flag)
    yield "tangent", dict(linear=True)
    for r, g, m in itertools.product((0, 1), repeat=3):
        yield f"factor{r}{g}{m}", dict(vary_rms=bool(r), curved=bool(g), multiply=bool(m))


def geometry(y, t, w, layers):
    """Uncentered displacement and its mixed component, before and after readout."""
    out = {}
    for label in ("all", *np.unique(layers)):
        mask = layers == label if label != "all" else np.ones(128, dtype=bool)
        a = y[:, mask]
        b = t[:, mask]
        output = out[str(label)] = {}
        for phase in ("raw", "mixed"):
            if phase == "mixed":
                center = lambda v: centered(v.reshape(90, 9, -1)).reshape(810, -1)
                a = center(a)
                b = center(b)
            x, z = a[LONG], b[LONG]
            g = w[:, mask].T
            output[phase] = dict(fit=explained(x, z), score=explained(x@g, z@g),
                       cosine=float(np.sum(x*z)/(np.linalg.norm(x)*np.linalg.norm(z))),
                       ratio=float(np.linalg.norm(z)/np.linalg.norm(x)))
    return out


def examine(key, fmt, bg, masks):
    label = name(key, fmt, bg)
    obj = read(label)
    assert obj["meta"] == dict(source(key + "_dev")["meta"], prefix=PROMPTS[fmt])
    assert obj["masks"] == json.loads(json.dumps(masks))
    assert obj["cases"] == CASES.tolist() and obj["site"] == list(SITES[key])
    assert obj["reference"] == list(BACKGROUNDS[bg]) and obj["lookup_bs"] == 90
    c = load(DATA/(label+".npz"))
    assert np.array_equal(c.keys, coordinates(masks["128"]))
    assert np.allclose(c.a["gram"], c.a["gram"].T)
    assert np.linalg.eigvalsh(c.a["gram"])[0] > -1.e-9
    assert max(obj["errors"].values()) < 1.e-7
    assert all(np.isfinite(x).all() for x in c.a.values())
    assert set(obj["settings"]) == set(masks)
    # Verify the full digit ranking, with ties resolved by vocabulary order.
    digits = np.asarray(obj["meta"]["digits"])
    def decode(values, field="ids", logits="logits"):
        y = np.asarray(values[field])
        z = np.asarray(values[logits])
        assert y.shape == (810,) and z.shape == (810, 10) and np.isfinite(z).all()
        numeric = np.isin(y, digits)
        assert np.array_equal(y[numeric], digits[z.argmax(1)[numeric]])
        return np.where(numeric, z.argmax(1), -1)
    genuine = decode(obj["joint"])
    responses = {}
    for experiment, options in interventions(c, masks):
        responses[experiment] = c.run(N, B, **options)
    y, v = responses["full"]
    assert np.allclose(y, obj["score"], rtol=1.e-9, atol=1.e-7)
    assert np.array_equal(y.argmax(1), np.asarray(obj["score"]).argmax(1))
    assert np.array_equal(y, responses["factor111"][0])
    assert np.allclose(responses["bias"][0], c.a["offset"])
    assert np.allclose(responses["bias"][1], 0.)
    for m in ("factor000", "tangent"):
        assert np.allclose(centered(responses[m][0].reshape(90, 9, 10)), 0.)
    left, right, bias = [responses[code] for code in ("left", "right", "bias")]
    responses["add"] = tuple(l+r-base for l, r, base in zip(left, right, bias))
    assert np.allclose(centered(responses["add"][0].reshape(90, 9, 10)), 0.)
    for z in responses.values():
        assert np.isfinite(z[0]).all() and np.isfinite(z[1]).all()
    ref = y.argmax(1)
    scores = {k: stats(h[0].argmax(1), ref, genuine) for k, h in responses.items()}
    scores["joint"] = stats(genuine, ref, genuine)
    for method in ("module", "reduced"):
        trial = obj["replay"][method]
        scores[method+"_read"] = stats(decode(trial, "direct", "direct_logits"), ref, genuine)
        scores[method+"_live"] = stats(decode(trial), ref, genuine)
    sizes = {}
    for group, raw in obj["settings"].items():
        x = np.asarray(raw)
        assert x.shape == (810, 10) and np.isfinite(x).all()
        sizes[group] = stats(x.argmax(1), ref, genuine)
        if group == "128":
            drift = float(np.max(np.abs(x-y)))
            assert drift < 1.e-2
    w = c.a["digit"][:, 108:]
    layers = c.keys[:, 0]
    target = unpack(obj["joint"]["channels"])
    native = unpack(obj["module"])
    predicted = v[:, 108:]
    geo = dict(continuous=geometry(target, predicted, w, layers),
               module=geometry(target, native, w, layers), rounding=geometry(native, predicted, w, layers))
    summary = dict(errors=obj["errors"], drift=drift, outcomes=scores, sizes=sizes, channels=geo)
    print(label, *[k+"="+str(scores[k]["hit"]) for k in ("joint", "full", "add", "h0", "h1",
                    "factor000", "factor011", "factor110", "relay", "strict", "module_read", "reduced_live")])
    print("sizes", [(k, v["hit"]) for k, v in sizes.items()])
    print("fit", [round(geo["continuous"]["all"][k][col], 3) for k in ("raw", "mixed")
                  for col in ("fit", "score")], flush=True)
    return summary


def main(partial):
    data = {}
    for key in SITES:
        if partial and not (DATA/(name(key, "original", "small")+".json.gz")).is_file():
            continue
        masks = select(key)
        for fmt in PROMPTS:
            for bg in BACKGROUNDS:
                label = name(key, fmt, bg)
                if partial and not (DATA/(label+".json.gz")).is_file():
                    continue
                data[label] = examine(key, fmt, bg, masks)
    if not partial:
        from tables_compact import render
        render(data)
    (ROOT / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)

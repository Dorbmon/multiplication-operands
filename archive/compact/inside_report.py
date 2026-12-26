"""Score the conditional paths and compare them to the matched forward passes."""
import base64
import json
import sys

import numpy as np

from inside_plan import ARMS, FORMATS, GEOMETRY, KINDS, SITES, cases, comparison_rows, design
from plan_compact import DATA, ROOT, coordinates, grid, name, read
from program import load
from edits import read_record
from scoring import load as source

LABELS = dict(zip(ARMS, ("Base", "Changed", "Base copy", "Changed copy", "S", "All", "Free", "Hold S",
             "Variance", "Shared", "Random", "First head", "Second head", "Omit first", "Omit last",
             "Two", "First MLP", "Last MLP", "Cut first", "Cut all", "Relay", "Two relay",
             "Two relay cut", "Two relay H1", "Two relay H2", "Skip",
             "Analytic", "Fixed norm", "Drop product", "Omit previous")))
COMPARE = (("changed", "sparse"), ("sparse", "cut_first"), ("sparse", "cut_all"),
           ("sparse", "both"), ("sparse", "relay"), ("sparse", "variance"), ("sparse", "random0"),
           ("strict", "strict_cut"), ("analytic", "drop_product"), ("analytic", "sparse"))
assert len(LABELS) == len(ARMS)


def count(v):
    return int(np.count_nonzero(v))


def baseline(key, fmt, kind, obj, observations, scores, ids):
    """Audit the identities and measured effects against the independent layout."""
    label = f"scale_{key}_{fmt}_{kind}"
    previous = read_record(label)
    assert previous["cases"] == obj["cases"] and previous["meta"] == obj["meta"]
    assert previous["bs"] == obj["bs"]
    old = previous["order"]
    idx = [old.index(c) for c in obj["order"]]
    assert sorted(idx) == list(range(128))
    records = previous["parts"]
    for name, field in ((scores, "scores"), (ids, "ids")):
        raw = np.concatenate([x[field] for x in records], axis=1)
        a, b = (1, 0) if kind == "native" else (0, 1)
        assert np.array_equal(name[0], raw[a])
        assert np.array_equal(name[1], raw[b])
    v = np.concatenate([np.frombuffer(base64.b64decode(x["channels"]), dtype="<f4")
                        .reshape(2, 3, 128) for x in records], axis=1)
    change = (v[a]-v[b])[:, idx]
    assert np.array_equal(-change, observations[0])


def response(target, pred, w):
    def compare(a, b):
        dot = (a*b).sum()
        den = np.linalg.norm(a)
        scale = np.linalg.norm(b)
        return dict(fit=float(1.-(np.linalg.norm(a-b)/den)**2), scale=float(scale/den),
                    cosine=float(dot/(scale*den)))
    return dict(channel=compare(target, pred), digit=compare(target@w.T, pred@w.T))


def examine(key, fmt, kind, masks, choices, partial):
    obj = read(f"paths_{key}_{fmt}_{kind}")
    assert obj["meta"] == dict(source(key + "_dev")["meta"], prefix=FORMATS[fmt][0])
    assert obj["arms"] == choices and tuple(obj["arms"]) == ARMS
    assert obj["operator"] == FORMATS[fmt][1] and obj["bs"] == 3
    assert obj["cases"] == (cases() if kind == "native" else comparison_rows())
    assert obj["geometry"] == list(GEOMETRY) and obj["order"] == coordinates(masks["128"]).tolist()
    rows = obj["parts"]
    digits = np.array(obj["meta"]["digits"])
    z = np.concatenate([np.frombuffer(base64.b64decode(t["channels"], validate=True), dtype="<f4")
                        .reshape(len(GEOMETRY), 3, 128) for t in rows], axis=1)
    assert z.shape[1] == len(obj["cases"]) and np.isfinite(z).all()
    N, B, *D = np.asarray(obj["cases"]).T
    true = digits[[int(str(v)[0]) for v in N*(D[0] if D else B)]]
    if D:
        selected = np.arange(len(N)) >= 200
        assert count(selected) == 1318
        secondary = ~selected
    else:
        test = set(map(tuple, grid()))
        mask = np.array([x in test for x in zip(N, B)])
        selected = mask & (N*B >= 100)
        secondary = mask & ~selected
        assert count(selected) == 398 and count(secondary) == 141
    order = coordinates(masks["128"])
    c = load(DATA / (name(key, "original", "small")+".npz"))
    assert np.array_equal(c.keys, order)
    w = c.a["digit"][:, 108:]
    out = dict(size=count(selected), secondary=count(secondary), geometry={})
    for layer in ["all", *np.unique(order[:, 0]).tolist()]:
        cols = np.ones(128, dtype=bool) if layer == "all" else order[:, 0] == layer
        a = z[:, selected][:, :, cols].astype(float)
        out["geometry"][str(layer)] = {m: response(a[0], test, w[:, cols]) for m, test in
                                      zip(GEOMETRY[1:], a[1:])}
    left, ix = np.unique(N[selected], return_inverse=True)
    sampling = np.random.default_rng(660).multinomial(len(left), np.ones(len(left))/len(left), 10000)
    den = sampling@np.bincount(ix)
    for scope in ("active", "direct"):
        res = out[scope] = dict(outcomes={}, contrasts={})
        ids = np.concatenate([q[scope]["ids"] for q in rows], axis=1)
        logits = np.concatenate([q[scope]["logits"] for q in rows], axis=1)
        assert ids.shape == (30, len(N)) and ids.min() >= 0 and logits.shape == ids.shape+(10,)
        assert np.isfinite(logits).all()
        numeric = np.isin(ids, digits)
        assert np.array_equal(ids[numeric], digits[logits.argmax(-1)[numeric]])
        for a in (ids, logits):
            assert np.array_equal(a[:2], a[2:4])
        if scope == "active":
            old_y, old_h = ids, logits
            try:
                baseline(key, fmt, kind, obj, z, logits, ids)
                out["checked"] = True
            except FileNotFoundError:
                if not partial:
                    raise
                out["checked"] = False
        else:
            assert np.array_equal(ids[0], old_y[0]) and np.array_equal(logits[0], old_h[0])
        correct = dict(zip(ARMS, ids == true))
        for m, y in zip(ARMS, ids):
            hit = correct[m]
            rec = res["outcomes"][m] = dict(hit=count(hit & selected), secondary=count(hit & secondary),
                        raw=count(hit), agree=count(selected & (y == old_y[1])),
                        altered=count(selected & (y != old_y[0])), fixed=count(selected & hit & ~correct["base"]),
                        hurt=count(selected & ~hit & correct["base"]))
            if D:
                rec["pairs"] = count(hit[200::2] & hit[201::2])
        for p, q in COMPARE:
            d = correct[p][selected].astype(int)-correct[q][selected]
            boot = sampling@np.bincount(ix, weights=d)/den
            res["contrasts"][p+"-"+q] = dict(wins=count(d > 0), losses=count(d < 0),
                        change=float(d.mean()), ci=np.quantile(boot, [.025, .975]).tolist())
    print(key, fmt, kind, out["checked"], *[k+"="+str(out["active"]["outcomes"][k]["hit"])
         for k in ("base", "changed", "sparse", "cut_first", "cut_all", "relay", "strict", "strict_cut",
                   "analytic", "drop_product", "random0")], flush=True)
    return out


def save(label, rows):
    path = ROOT.parent / "tables" / ("graph_inside_" + label + ".tex")
    path.write_text("".join(" & ".join(map(str, v)) + r" \\" + "\n" for v in rows))


def render(data):
    comparisons, geometry = [], []
    for key in SITES:
        model = "2.5" if key == "q25" else "3.5"
        for kind in KINDS:
            block = [data[f"{key}_{fmt}_{kind}"] for fmt in FORMATS]
            assert all(z["checked"] for z in block)
            rows = []
            for m in ARMS:
                row = [LABELS[m]]
                for t in block:
                    a, b = [t[s]["outcomes"][m] for s in ("active", "direct")]
                    row += [a["hit"], a["agree"], a["secondary"], b["hit"]]
                    if kind == "transfer":
                        row += [a["pairs"]]
                rows.append(row)
            save(key + "_" + kind, rows)
            for tag, t in zip(("O", "F", "X"), block):
                meta = [model, tag, "Ord" if kind == "native" else "Sub"]
                row = meta[:]
                for k in ("sparse-cut_first", "sparse-both", "analytic-drop_product"):
                    v = t["active"]["contrasts"][k]
                    row.extend([v["wins"], v["losses"], *[f"{a*100:.1f}" for a in v["ci"]]])
                comparisons.append(row)
                row = meta[:]
                for m in ("sparse", "cut_first", "relay", "analytic", "fixed_norm", "drop_product"):
                    v = t["geometry"]["all"][m]
                    row += [f"{v[h]['fit']:.2f}" for h in ("channel", "digit")]
                geometry.append(row)
    save("contrasts", comparisons)
    save("channels", geometry)


def main(partial):
    data = {}
    for key in SITES:
        if partial and not list(DATA.glob("paths_"+key+"_*")):
            continue
        masks, choices = design(key)
        for fmt in FORMATS:
            for kind in KINDS:
                name = f"{key}_{fmt}_{kind}"
                if partial and not (DATA/("paths_"+name+".json.gz")).is_file():
                    continue
                data[name] = examine(key, fmt, kind, masks, choices, partial)
    if not partial:
        render(data)
    (ROOT / "inside_results.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)

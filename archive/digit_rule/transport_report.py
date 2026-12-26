"""Audit the frozen prompt test, exact generations and channel displacements."""
import base64
import json
import sys

import numpy as np

from edits import read_record
from factors import DATA, ROOT, SITES, TRAIN, Rule
from scoring import load
from transport_plan import FORMATS, GROUPS, comparison_rows, conditions, prior_masks


def count(x):
    return int(np.count_nonzero(x))


def contribution(d, y, a):
    """Agreement with a displacement, treating a missing response as zero."""
    assert d.shape == y.shape == a.shape and all(np.isfinite(q).all() for q in (d, y, a))
    scale = np.square(d).sum()
    if scale == 0:
        return None

    def metric(v):
        norm = np.square(v).sum()
        return dict(cosine=float((v*d).sum()/np.sqrt(norm*scale)) if norm else None,
                    error=float(np.sqrt(np.square(v-d).sum()/scale)),
                    scale=float(np.sqrt(norm/scale)))

    return dict(size=d.shape[1], energy=float(scale), formula=metric(y), additive=metric(a),
                mixed=metric(y - a))


def displacement(rule, obs, n, b, d, sets):
    """Reconstruct independently, from the saved factor tables in float64."""
    layers = {}
    pool = {name: [] for name in GROUPS}
    for i, m in sets.items():
        cols = m["union"]
        g, u = [rule.raw[k+str(i)][:, cols].astype(float) for k in ("g", "u")]
        z = np.asarray(obs["right"][str(i)], dtype=float)
        assert z.shape == (9, len(cols))
        lg, lu = g[:90], u[:90]
        rg, ru = [a[d+89]-a[b+89] for a in (g, u)]
        right = z[d-1]-z[b-1]
        y = right + lg[n-10]*ru + lu[n-10]*rg
        a = right + lg[TRAIN].mean(0)*ru + lu[TRAIN].mean(0)*rg
        raw = [np.frombuffer(base64.b64decode(q["channels"][str(i)]), dtype="<f4")
               for q in obs["parts"]]
        delta = np.concatenate(raw).reshape(len(n), len(cols)).astype(float)
        row = layers[str(i)] = {}
        for name, positions in m.items():
            w = np.isin(cols, positions)
            vals = tuple(v[:, w] for v in (delta, y, a))
            row[name] = contribution(*vals)
            pool[name].append(vals)
    total = {name: contribution(*(np.hstack(z) for z in zip(*blocks)))
             for name, blocks in pool.items()}
    layers["all"] = total
    return layers


def examine(key, fmt, rule, sets):
    prefix, op = FORMATS[fmt]
    obj = read_record("transport_" + key + "_" + fmt)
    assert obj["meta"] == dict(load(key + "_dev")["meta"], prefix=prefix)
    assert obj["operator"] == op and obj["cases"] == comparison_rows()
    expected = json.loads(json.dumps(conditions()))
    assert obj["arms"] == expected and list(obj["arms"]) == list(expected)
    assert obj["masks"] == {str(k): v for k, v in sets.items()}
    n, b, d = np.array(obj["cases"]).T
    rows, bs = len(n), obj["bs"]
    tok = np.asarray(obj["meta"]["digits"])
    ids = []
    scores = []
    for i, part in enumerate(obj["parts"]):
        step = min(bs, rows-i*bs)
        p = np.asarray(part["ids"])
        logits = np.asarray(part["logits"])
        assert p.shape == (len(expected), step, 4)
        assert logits.shape == (len(expected), step, 10)
        assert p.min() >= 0 and np.isfinite(logits).all()
        known = np.isin(p[:, :, 0], tok)
        assert np.array_equal(p[:, :, 0][known], tok[logits.argmax(2)[known]])
        for j, m in sets.items():
            assert len(base64.b64decode(part["channels"][str(j)], validate=True)) == 4*step*len(m["union"])
        ids.append(p)
        scores.append(logits)
    for collection in (ids, scores):
        v = np.concatenate(collection, axis=1)
        assert v.shape[1] == rows
        by_arm = dict(zip(expected, v))
        assert np.array_equal(by_arm["sham"], by_arm["clean"])
        assert np.array_equal(by_arm["read"], by_arm["identity"])
        if collection is ids:
            assert np.array_equal(by_arm["later"][:, 0], by_arm["clean"][:, 0])
            assert np.array_equal(by_arm["clean"][200::2], by_arm["target"][201::2])
            assert np.array_equal(by_arm["target"][200::2], by_arm["clean"][201::2])
            pred = by_arm
        else:
            assert np.array_equal(by_arm["later"], by_arm["clean"])
            assert np.array_equal(by_arm["initial"], by_arm["read"])
            assert np.array_equal(by_arm["estimate_selected"], by_arm["estimate_alone"])
    assert np.array_equal(np.array(obj["cases"])[200::2][:, [0, 2, 1]],
                          np.array(obj["cases"])[201::2])

    def target(values):
        return np.asarray([[*tok[[int(q) for q in str(x)]], *obj["meta"]["nl"]] for x in values])

    final = target(n*d)
    ok = (pred["clean"] == target(n*b)).all(1) & (pred["target"] == final).all(1)
    projection = displacement(rule, obj, n, b, d, sets)
    return (ok, {name: (x == final).all(1) for name, x in pred.items()},
            {name: x[:, 0] == final[:, 0] for name, x in pred.items()}, projection, obj["right"])


def stats(fmt, test, common):
    ok, success, first, projection, _ = test
    assert np.array_equal(ok[200::2], ok[201::2])
    n, b, d = np.asarray(comparison_rows()).T
    subjects = np.arange(len(n))
    output = dict(geometry=projection)
    pairs = [("read", "hold_shared"), ("hold_selected_only", "hold_variance_only"),
             ("estimate_selected", "additive_selected"),
             ("estimate_selected", "adjusted_selected"),
             ("estimate_selected", "estimate_variance"),
             ("estimate_selected", "estimate_alone"),
             ("estimate_selected", "estimate_shared"),
             ("read", "remove_centered_selected")]
    for panel, w in {"initial": subjects < 200, "extra": subjects >= 200}.items():
        mask = ok & w
        shared = common & w
        grouped, ix = np.unique(n[mask], return_inverse=True)
        assert len(grouped) > 0
        sampler = np.random.default_rng(20261213)
        weights = sampler.multinomial(len(grouped), np.ones(len(grouped))/len(grouped), 10000)
        den = weights @ np.bincount(ix)
        report = output[panel] = dict(size=count(w), eligible=count(mask), common=count(shared),
                                     left=len(grouped), results={}, differences={})
        for k, h in success.items():
            r = report["results"][k] = dict(exact=count(h & mask), raw=count(h & w),
                                             common=count(h & shared), first=count(first[k] & mask))
            if panel == "extra":
                r["both"] = count(mask[200::2] & h[200::2] & h[201::2])
        for x, y in pairs:
            delta = success[x][mask].astype(int) - success[y][mask].astype(int)
            sample = weights @ np.bincount(ix, weights=delta) / den
            report["differences"][x + "-" + y] = dict(wins=count(delta > 0), losses=count(delta < 0),
                    difference=float(delta.mean()), ci=np.quantile(sample, [.025, .975]).tolist())
        print(fmt, panel, report["eligible"], report["common"], [report["results"][k]["exact"] for k in
             ("natural", "read", "hold_shared", "hold_selected_only", "hold_variance_only",
              "estimate_selected", "additive_selected", "adjusted_selected", "estimate_variance",
              "estimate_shared", "estimate_alone")], flush=True)
    return output


def write(name, rows):
    path = ROOT.parent / "tables" / ("transport_" + name + ".tex")
    path.write_text("".join(" & ".join(map(str, r)) + r" \\" + "\n" for r in rows))


def tabulate(data):
    names = dict(clean="Ordinary", target="Alternative", sham="Sham", natural="Natural", read="Read",
                 later="Later", initial="Initial", identity="Identity", estimate_alone="Predict at E only",
                 estimate_last="Predict last", estimate_early="Predict earlier")
    for group, tag in zip(GROUPS, ("S", "V", "Shared", "S only", "V only", "Union")):
        for label, prefix in (("hold", "Hold"), ("give", "Give"), ("estimate", "Predict"),
                              ("additive", "Add"), ("adjusted", "Size"), ("left_wrong", "Other"),
                              ("centered", "Mixed"), ("remove_centered", "Remove mixed"),
                              ("remove_additive", "Remove add"), ("remove_twice", "Remove twice"),
                              ("remove_estimate", "Remove full")):
            names[label + "_" + group] = prefix + " " + tag
    changes, geometry = [], []
    for key, all_tests in data.items():
        model = "2.5" if key == "q25" else "3.5"
        order = [test[k] for test in all_tests.values() for k in ("initial", "extra")]
        rows = []
        for label, col in (("Eligible", "eligible"), ("Common", "common"), ("All", "size")):
            rows.append([label] + [v for s in order for v in [s[col], "--", "--"]])
        for name in conditions():
            rows.append([names[name]] + [s["results"][name][k] for s in order
                                        for k in ("exact", "common", "raw")])
        write(key, rows)
        for tag, t in all_tests.items():
            f = {"original": "O", "fresh": "F", "times": "X"}[tag]
            for group, g in zip(GROUPS, ("S", "V", "Shared", "S only", "V only", "Union")):
                v = t["geometry"]["all"][group]
                geo = [model, f, g, v["size"]]
                for k in ("formula", "additive", "mixed"):
                    geo += [f"{v[k][p]:.3f}" for p in ("cosine", "error", "scale")]
                geometry.append(geo)
            for n in ("initial", "extra"):
                q = t[n]
                row = [model, f, q["size"], q["eligible"], q["left"]]
                for k in ("estimate_selected-additive_selected", "estimate_selected-estimate_variance",
                          "read-hold_shared"):
                    u = q["differences"][k]
                    row.extend([u["wins"], u["losses"], *[f"{v*100:.1f}" for v in u["ci"]]])
                changes.append(row)
    write("changes", changes)
    write("geometry", geometry)


def main(partial):
    data = {}
    for k in SITES:
        tags = [tag for tag in FORMATS if (DATA / f"transport_{k}_{tag}.json.gz").is_file() or not partial]
        if not tags:
            continue
        sets = prior_masks(k)
        rule = Rule(k + "_original_small")
        tests = {fmt: examine(k, fmt, rule, sets) for fmt in tags}
        assert all(t[-1] == tests[tags[0]][-1] for t in tests.values())
        common = np.logical_and.reduce([q[0] for q in tests.values()])
        data[k] = {fmt: stats(k + "_" + fmt, q, common) for fmt, q in tests.items()}
    if sum(len(x) for x in data.values()) == len(SITES)*len(FORMATS):
        tabulate(data)
    (ROOT / "transport_results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)

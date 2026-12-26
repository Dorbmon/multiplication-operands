"""Verify predictions and test channel estimates in three coordinate systems."""
import base64
import json
import sys

import numpy as np

from edits import read_record
from factors import DATA, ROOT, SITES, TRAIN, grid
from native_plan import cases, channel_order
from native_report import FORM, count, read
from scales import METHODS, conditions, setup
from scoring import load
from transport_plan import FORMATS, comparison_rows

KINDS = ("native", "transfer")
TITLES = {"exact": "Full", "additive": "Add", "adjusted": "Size", "wrong": "Other",
          "centered": "Mixed", "global": "One", "layer": "Layer", "channel": "Channel",
          "two": "Two", "add_fit": "Fit add", "table_fit": "Digit", "row": "Centered",
          "size": "Layer size", "reflect": "Layer other", "live": "Live", "mean": "Mean",
          "read": "Read", "sham_live": "Live identity", "sham_read": "Read identity",
          "sham_mean": "Mean identity", "first": "First", "second": "Second",
          "rest": "Rest", "all": "All heads", "table": "Table",
          "restore_all": "Restore", "hold_all": "Hold"}
for k in METHODS:
    TITLES["minus_"+k] = "Remove "+TITLES[k].lower()
    TITLES["with_"+k] = "With "+TITLES[k].lower()


def decode(obj, key, tag, kind, order, gains):
    prefix, op = FORMATS[tag]
    assert obj["meta"] == dict(load(key+"_dev")["meta"], prefix=prefix)
    assert obj["operator"] == op and obj["bs"] == 3
    assert obj["cases"] == (cases() if kind == "native" else comparison_rows())
    assert obj["order"] == order.tolist()
    assert list(obj["arms"]) == list(conditions(kind))
    assert obj["arms"] == json.loads(json.dumps(conditions(kind)))
    assert set(obj["gains"]) == set(gains)
    assert all(np.allclose(obj["gains"][k], v, atol=1.e-12, rtol=1.e-12) for k, v in gains.items())
    gram = np.array(obj["gram"])
    assert gram.shape == (128, 128) and np.allclose(gram, gram.T)
    assert np.isfinite(gram).all() and np.linalg.eigvalsh(gram)[0] > 0
    digits = np.asarray(obj["meta"]["digits"])
    records = obj["parts"]
    assert len(records)*3 == len(obj["cases"])
    ids = np.concatenate([q["ids"] for q in records], axis=1)
    scores = np.concatenate([q["scores"] for q in records], axis=1)
    obs = np.concatenate([np.frombuffer(base64.b64decode(q["channels"], validate=True),
                          dtype="<f4").reshape(2, 3, 128) for q in records], axis=1)
    assert ids.shape == (30, len(obj["cases"])) and ids.min() >= 0
    assert scores.shape == ids.shape+(10,) and np.isfinite(scores).all()
    assert np.isfinite(obs).all()
    for v in (ids, scores):
        assert np.array_equal(v[:2], v[2:4])
    mask = np.isin(ids, digits)
    assert np.array_equal(ids[mask], digits[scores.argmax(-1)[mask]])
    return digits, gram, dict(zip(obj["arms"], ids)), dict(zip(obj["arms"], scores)), obs


def diagnostics(obs, predictions, order, gram, coeff):
    """Sum squared displacements in channels, residual and direct digit coordinates."""
    output = {}
    for i in [None, *np.unique(order[:, 0])]:
        chosen = order[:, 0] == i if i is not None else np.ones(128, dtype=bool)
        w = coeff[:, chosen]
        g = gram[chosen][:, chosen]
        d = obs[:, chosen]
        def products(x, y):
            return np.array([(x*y).sum(), ((x@g)*y).sum(), ((x@w.T)*(y@w.T)).sum()])
        actual = products(d, d)
        assert (actual > 0).all()
        row = output["all" if i is None else str(i)] = {}
        for name, p in predictions.items():
            v = p[:, chosen]
            cross, size = products(d, v), products(v, v)
            er = products(d-v, d-v)
            assert np.allclose(er, actual + size - 2*cross, rtol=1.e-5, atol=1.e-7)
            assert (size > 0).all()
            row[name] = {k: dict(fit=float(1-er[j]/actual[j]), scale=float(np.sqrt(size[j]/actual[j])),
                         cosine=float(cross[j]/np.sqrt(size[j]*actual[j]))) for j, k in
                         enumerate(("channel", "residual", "score"))}
    return output


def evaluate(key, fmt, kind, source, baseline, model):
    order, gains, predictions, w = model
    digits, gram, ids, scores, obs = source
    N, B, *D = np.asarray(cases() if kind == "native" else comparison_rows()).T
    n, b = N-10, B-1
    t = D[0] if D else B
    truth = digits[[int(str(x)[0]) for x in N*t]]
    good = {k: y == truth for k, y in ids.items()}
    control = {}
    if kind == "native":
        tested = np.array([list(x) in test_grid for x in zip(N, B)])
        primary = tested & (N*B >= 100)
        assert count(primary) == 398 and count(tested) == 539
        assert not TRAIN[n[primary]].any()
        delta = obs[0].astype(float) - obs[1]
        proposals = {k: y[n, b] for k, y in predictions.items()}
        panels = dict(long=primary, all=tested, full=N > 0)
        if fmt == "original":
            archive = load(key + "_ordinary")
            assert archive["facts"] == cases() and archive["bs"] == 90
            control["earlier"] = count(ids["live"] != archive["first"])
        # The first ordinary study had another batch shape and no suffix at E.
        _, _, first, previous, old = read(key, fmt, order)
        control["rerun"] = {}
        for k, h in dict(live="live", mean="mean", restore_all="restore_all", hold_all="hold_all",
                 exact="supply_all", additive="give_additive", adjusted="give_adjusted",
                 centered="give_centered", wrong="give_wrong").items():
            flip = ids[k] != first[h]
            control["rerun"][k] = dict(any=count(flip), long=count(flip & primary),
                           maximum=float(np.abs(scores[k]-previous[h]).max()),
                           hit_change=count(primary & good[k])-count(primary & (first[h] == truth)))
        control["displacement_energy_ratio"] = float(np.linalg.norm(delta-(old[0]-old[1]).reshape(-1, 128)) /
                                                       np.linalg.norm(delta))
    else:
        assert np.array_equal(gram, baseline[1])
        old_id = baseline[2]["live"].reshape(90, 9)
        old_z = baseline[4][0].reshape(90, 9, 128)
        assert not TRAIN[n].any()
        assert np.array_equal(obs[0], old_z[n, b])
        assert np.array_equal(ids["live"], old_id[n, b])
        assert np.array_equal(scores["live"], baseline[3]["live"].reshape(90, 9, 10)[n, b])
        d = t-1
        eligible = (ids["live"] == digits[N*B//100]) & (old_id[n, d] == truth)
        primary = np.arange(len(n)) >= 200
        assert count(primary) == 1318 and np.array_equal(eligible[200::2], eligible[201::2])
        delta = obs[1].astype(float) - obs[0]
        proposals = {k: y[n, d]-y[n, b] for k, y in predictions.items()}
        panels = dict(extra=primary, eligible=eligible & primary, initial=~primary, full=N > 0)
        # The row centering term vanishes identically in a same-left difference.
        assert np.allclose(proposals["exact"], proposals["row"])
        for field in (ids, scores):
            assert np.array_equal(field["exact"], field["row"])
    output = dict(checks=control)
    output["vectors"] = diagnostics(delta[primary], {k: v[primary] for k, v in proposals.items()}, order, gram, w)
    for panel, take in panels.items():
        out = output[panel] = dict(size=count(take), hits={}, agree={}, both={})
        for k, y in ids.items():
            out["hits"][k] = count(good[k] & take)
            out["agree"][k] = count((y == ids["live" if kind == "native" else "read"]) & take)
            if panel in ("extra", "eligible"):
                out["both"][k] = count((good[k] & take)[200::2] & good[k][201::2])
        if take is not primary:
            continue
        comp = out["contrasts"] = {}
        left, ix = np.unique(n[take], return_inverse=True)
        sample = np.random.default_rng(7643).multinomial(len(left), np.ones(len(left))/len(left), 10000)
        den = sample @ np.bincount(ix)
        for h in ("exact", "size", "reflect", "two", "table_fit", "add_fit", "channel"):
            diff = good["layer"][take].astype(int)-good[h][take]
            dist = sample @ np.bincount(ix, weights=diff)/den
            comp[h] = dict(wins=count(diff > 0), losses=count(diff < 0), diff=float(diff.mean()),
                           ci=np.quantile(dist, [.025, .975]).tolist())
        print(key, fmt, kind, [(k, out["hits"][k]) for k in
            ("live", "mean" if kind == "native" else "read", "exact", "layer", "channel", "size", "add_fit")])
        for k in ("exact", "layer"):
            print(k, *[round(v["fit"], 3) for v in output["vectors"]["all"][k].values()])
    return output


def save(name, rows):
    p = ROOT.parent / "tables" / ("scale_" + name + ".tex")
    p.write_text("".join(" & ".join(map(str, x)) + r" \\" + "\n" for x in rows))


def render(data):
    gains, discrepancy, tests = [], [], []
    for key, record in data.items():
        name = "2.5" if key == "q25" else "3.5"
        layers = np.asarray(record["order"])[:, 0]
        for i in np.unique(layers):
            row = [name, i, count(layers == i)]
            for k in ("global", "layer", "main", "mix", "channel"):
                a = np.array(record["gains"][k])[layers == i]
                if k == "channel":
                    row += [f"{q:.3f}" for q in (a.min(), np.median(a), a.max())]
                else:
                    row += [f"{a[0]:.3f}"]
            gains.append(row)
        for tag in FORMATS:
            c = record[tag]["native"]["checks"]
            r = c["rerun"]
            row = [name, FORM[tag], c.get("earlier", "--")]
            for k in ("live", "mean", "exact", "additive"):
                row += [r[k][t] for t in ("any", "long", "hit_change")]
            discrepancy.append(row)
        for kind, panel in zip(KINDS, ("long", "extra")):
            rows = []
            for label in conditions(kind):
                row = [TITLES[label]]
                for fmt in FORMATS:
                    test = record[fmt][kind]
                    report = test[panel]
                    row += [report["hits"][label], report["agree"][label]]
                    if panel == "extra":
                        row += [report["both"][label], test["eligible"]["hits"][label],
                                test["initial"]["hits"][label]]
                    else:
                        row += [test["all"]["hits"][label], test["full"]["hits"][label]]
                rows.append(row)
            save(key + "_" + kind, rows)
            for fmt in FORMATS:
                row = [name, FORM[fmt], "Ord" if kind == "native" else "Sub"]
                for k in ("exact", "size", "table_fit"):
                    q = record[fmt][kind][panel]["contrasts"][k]
                    row.extend([q["wins"], q["losses"], *[f"{v*100:.1f}" for v in q["ci"]]])
                tests.append(row)
        table = []
        for kind in KINDS:
            for code in METHODS:
                row = ["Ord" if kind == "native" else "Sub", TITLES[code]]
                for fmt in FORMATS:
                    v = record[fmt][kind]["vectors"]["all"][code]
                    row.extend([f"{v[k]['fit']:.2f}" for k in ("channel", "residual", "score")])
                    row += [f"{v['channel']['scale']:.2f}"]
                table.append(row)
        save(key+"_geometry", table)
    save("gains", gains)
    save("sensitivity", discrepancy)
    save("contrasts", tests)


test_grid = grid()


def main(partial):
    data = {}
    for key in SITES:
        files = {(fmt, kind): f"scale_{key}_{fmt}_{kind}" for fmt in FORMATS for kind in KINDS}
        if partial:
            files = {k: v for k, v in files.items() if (DATA/(v+".json.gz")).is_file()}
            if not files:
                continue
        order, gains, predictions = setup(key)
        rule, ids, layer, columns, groups = channel_order(key)
        model = order, gains, predictions, rule.w[:, ids]
        report = data[key] = dict(order=order.tolist(), gains={k: v.tolist() for k, v in gains.items()})
        records = {k: decode(read_record(v), key, *k, order, gains) for k, v in files.items()}
        gram = next(iter(records.values()))[1]
        assert all(np.array_equal(g[1], gram) for g in records.values())
        for (fmt, kind), obs in records.items():
            report.setdefault(fmt, {})[kind] = evaluate(key, fmt, kind, obs, records[fmt, "native"], model)
    if not partial:
        render(data)
    (ROOT / "scale_results.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)

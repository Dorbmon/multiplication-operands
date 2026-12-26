"""Verify ordinary predictions, preservation, restoration and geometric agreement."""
import base64
import json
import sys

import numpy as np

from algebra import centered, explained
from algebra_tables import LABELS
from edits import read_record
from factors import DATA, ROOT, SITES, TRAIN, grid
from native_plan import cases, channel_order, conditions, estimates
from scoring import load
from transport_plan import FORMATS

TITLES = dict(live="Live", mean="Mean", sham_live="Live identity", sham_mean="Mean identity",
              first="First", second="Second", rest="Rest", all="All heads", table="Digit table")
VARIANTS = dict(additive="Add", adjusted="Size", centered="Mixed", exact="Full",
                wrong="Other", gate_left="Left gate", up_left="Left up", right="Right")
for k, label in conditions().items():
    if "_" in k:
        a, b = k.split("_", 1)
        if a == "give":
            TITLES[k] = VARIANTS.get(b, LABELS.get(b))
        elif a == "remove":
            TITLES[k] = "Remove " + VARIANTS[b].lower()
        elif a != "sham":
            TITLES[k] = {"supply": "Predict", "hold": "Hold", "restore": "Restore"}[a] + " " + b
assert set(conditions()) == set(TITLES) and all(TITLES.values())
FORM = dict(original="O", fresh="F", times="X")


def count(mask):
    return int(np.count_nonzero(mask))


def read(key, fmt, order):
    raw = read_record(f"native_{key}_{fmt}")
    prefix, op = FORMATS[fmt]
    assert raw["meta"] == dict(load(key+"_dev")["meta"], prefix=prefix)
    assert raw["operator"] == op and raw["cases"] == cases()
    assert list(raw["arms"]) == list(conditions()) and raw["arms"] == json.loads(json.dumps(conditions()))
    assert raw["order"] == order.tolist()
    b = raw["bs"]
    digits = np.asarray(raw["meta"]["digits"])
    z = np.asarray(raw["reference"])
    assert z.shape == (10, 128) and np.isfinite(z).all()
    obs = np.empty((2, 810, 128))
    winners = []
    margins = []
    for j, result in enumerate(raw["parts"]):
        m = min(b, 810-b*j)
        y = np.asarray(result["ids"])
        s = np.asarray(result["scores"])
        assert y.shape == (len(conditions()), m) and s.shape == y.shape+(10,)
        assert y.min() >= 0 and np.isfinite(s).all()
        numeric = np.isin(y, digits)
        assert np.array_equal(y[numeric], digits[s.argmax(-1)[numeric]])
        for field in (s, y):
            assert np.array_equal(field[:2], field[2:4])
        winners.append(y)
        margins.append(s)
        for layer in np.unique(order[:, 0]):
            cols = order[:, 0] == layer
            v = np.frombuffer(base64.b64decode(result["channels"][str(layer)], validate=True), dtype="<f4")
            obs[:, j*b:j*b+m, :][:, :, cols] = v.reshape(2, m, count(cols))
    ids = dict(zip(conditions(), np.concatenate(winners, axis=1)))
    scores = dict(zip(conditions(), np.concatenate(margins, axis=1)))
    assert ids["live"].shape == (810,) and np.isfinite(obs).all()
    return digits, z, ids, scores, obs.reshape(2, 90, 9, 128)


def activation(live, mean, estimate, layers, groups, take):
    """Compare predicted displacement and interaction to the observed ones."""
    m = take.reshape(90, 9)
    a, b = centered(live), centered(mean)
    delta = live-mean
    k = a-b
    assert np.allclose(k, centered(delta))
    out = {}
    for label, c in {**groups, **{str(i): layers == i for i in np.unique(layers)}}.items():
        if not np.any(c):
            continue
        x = delta[m][:, c]
        y = k[m][:, c]
        perturb = a[m][:, c]
        rest = b[m][:, c]
        energy = lambda mat: float(np.square(mat).sum())
        info = out[label] = dict(size=count(c), energy=energy(x), centered=energy(y),
                                 live=energy(perturb), mean=energy(rest), variants={})
        for code, pred in estimate.items():
            t = pred[m][:, c]
            v = centered(pred)[m][:, c]
            info["variants"][code] = dict(fit=explained(x, t), mixed=explained(y, v),
                         native=explained(perturb, v), scale=float(np.linalg.norm(t)/np.linalg.norm(x)))
    return out


def report(key, fmt, order, estimates_dict, record, groups):
    digits, z, ids, logits, obs = record
    n, b = np.asarray(cases()).T
    leading = np.array([int(str(v)[0]) for v in n*b])
    gold = digits[leading]
    ok = {k: v == gold for k, v in ids.items()}
    live, mean = ok["live"], ok["mean"]
    mask = np.array([v in gridset for v in zip(n, b)])
    assert np.array_equal(np.asarray(cases())[mask], np.asarray(grid()))
    assert not TRAIN[n[mask]-10].any()
    long = mask & (n*b >= 100)
    assert count(long) == 398 and count(mask) == 539
    prefix, op = FORMATS[fmt]
    seen = np.asarray([f"{a}{op}{c}=" in prefix for a, c in cases()])
    assert not (long & seen).any()
    out = dict(geometry=activation(*obs, estimates_dict, order[:, 0], groups, long))
    def margin(h):
        sel = h[np.arange(810), leading]
        high = np.where(np.arange(10) == leading[:, None], -np.inf, h).max(-1)
        return sel-high
    for panel, m in dict(long=long, short=mask & ~long, short_new=mask & ~long & ~seen,
                         demo=seen, test=mask, full=np.ones(len(n), dtype=bool)).items():
        v = out[panel] = dict(size=count(m), results={})
        for k in conditions():
            h = ok[k]
            r = v["results"][k] = dict(hits=count(m & h), win=count(m & h & ~mean),
                   loss=count(m & ~h & mean), match=count(m & (ids[k] == ids["live"])),
                   errors=count(m & ~live & (ids[k] == ids["live"])), fixed=count(m & h & live & ~mean),
                   nonnumeric=count(m & ~np.isin(ids[k], digits)), margin=float(margin(logits[k])[m].mean()))
            assert r["win"]-r["loss"] == r["hits"]-count(m & mean)
        if panel != "long":
            continue
        u, ix = np.unique(n[m], return_inverse=True)
        rng = np.random.default_rng(16853)
        sample = rng.multinomial(len(u), np.ones(len(u))/len(u), 10000)
        den = sample @ np.bincount(ix)
        differences = v["contrasts"] = {}
        for k, dst in [(k, "give_additive") for k in conditions()] + [
                ("live", "mean"), ("restore_all", "mean"), ("live", "hold_all"),
                ("supply_all", "give_adjusted"), ("supply_all", "give_wrong"),
                ("supply_all", "mean"), ("supply_early", "supply_all")]:
            delta = ok[k][m].astype(int)-ok[dst][m]
            boot = (sample @ np.bincount(ix, weights=delta))/den
            differences[k+"-"+dst] = dict(wins=count(delta > 0), losses=count(delta < 0),
                         rate=float(delta.mean()), ci=np.quantile(boot, [.025, .975]).tolist())
    print(key, fmt, *(f"{k}={out['long']['results'][k]['hits']}" for k in (
        "live", "mean", "first", "second", "rest", "all", "restore_all", "hold_all", "supply_all",
        "give_additive", "give_adjusted", "give_wrong", "supply_early", "give_product4", "give_rank4")))
    print("Full, add, centered displacement fits", *(round(out["geometry"]["all"]["variants"][k][v], 3)
          for k, v in (("exact", "fit"), ("additive", "fit"), ("exact", "mixed"))))
    return out


def save(tag, rows):
    p = ROOT.parent / "tables" / ("native_" + tag + ".tex")
    p.write_text("".join(" & ".join(map(str, t)) + r" \\" + "\n" for t in rows))


def tables(data):
    rows, changes, geo = [], [], []
    for key, all_tests in data.items():
        model = "2.5" if key == "q25" else "3.5"
        results = []
        for code, title in TITLES.items():
            row = [title]
            for fmt, d in all_tests.items():
                z = d["long"]["results"][code]
                row.extend([z[k] for k in ("hits", "win", "loss", "match", "errors")])
            results.append(row)
        save(key, results)
        for fmt, test in all_tests.items():
            here = [model, FORM[fmt]]
            for tag in ("long", "short_new", "full"):
                q = test[tag]
                rows.append(here + [{"long": "3", "short_new": "2", "full": "All"}[tag], q["size"]] +
                            [q["results"][k]["hits"] for k in ("live", "mean", "table", "hold_all",
                             "restore_all", "supply_all", "give_additive", "give_adjusted", "give_wrong", "give_rank4")])
            row = here[:]
            for key2 in ("live-mean", "supply_all-give_additive", "supply_all-give_adjusted"):
                a = test["long"]["contrasts"][key2]
                row.extend([a["wins"], a["losses"], *[f"{x*100:.1f}" for x in a["ci"]]])
            changes.append(row)
            for block, d in test["geometry"].items():
                if block in ("last", "early"):
                    continue
                r = d["variants"]
                geo.append(here + [block.capitalize(), d["size"], f"{d['mean']/d['live']:.3f}"] +
                           [f"{r[k][s]:.3f}" for k, s in (("additive", "fit"), ("exact", "fit"),
                            ("exact", "mixed"), ("exact", "native"), ("product4", "mixed"), ("rank4", "mixed"))])
    save("summary", rows)
    save("changes", changes)
    save("geometry", geo)


gridset = set(map(tuple, grid()))


def main(partial):
    data = {}
    for key in SITES:
        tags = [t for t in FORMATS if not partial or (DATA/f"native_{key}_{t}.json.gz").is_file()]
        if not tags:
            continue
        rule, ids, layers, channels, groups = channel_order(key)
        order = np.column_stack((layers, channels))
        tests = {fmt: read(key, fmt, order) for fmt in tags}
        z = tests[tags[0]][1]
        assert all(np.array_equal(q[1], z) for q in tests.values())
        pred = estimates(rule, ids, layers, z[0], z[1:])
        data[key] = {fmt: report(key, fmt, order, pred, record, groups) for fmt, record in tests.items()}
        for fmt in tags:
            other = DATA / f"transport_{key}_{fmt}.json.gz"
            if other.exists():
                ref = read_record(other.stem.split(".")[0])
                for i in rule.blocks:
                    ix = order[:, 0] == i
                    cols = ref["masks"][str(i)]["union"]
                    positions = [cols.index(v) for v in order[ix, 1]]
                    assert np.array_equal(np.array(ref["right"][str(i)])[:, positions], z[1:, ix])
    if sum(map(len, data.values())) == len(SITES)*len(FORMATS):
        tables(data)
    (ROOT / "native_results.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)

"""Audit the independent, weight-only runs, derivatives and restricted upper paths."""
import json
import sys

import numpy as np

from plan_compact import BACKGROUNDS, DATA, PROMPTS, ROOT, SITES, TRAIN, coordinates, name, read
from late_plan import PRIMARY, SIZES, select_channels
from late import load
sys.path.insert(0, str(ROOT))
from report import CASES, LONG, N, B, TRUTH, count, stats

LABELS = {
    "all": "All upper", "256": "Selected", "lower": "No upper", "fold": "All tangent",
    "linear": "S tangent", "variance": "Variance", "matched": "Matched", "direct": "Direct",
    "without": "Remove S", "without_random": "Remove random",
    "add": "Add below", "late_sum": "Add above", "mixed": "Mixed", "skip": "Skip",
    "cut": "Cut first", "relay": "Relay", "two": "Two", "input0": "First head", "input1": "Second head",
    "up_fixed": "Fix upper norm", "lo_fixed": "Fix lower norm",
    "up_product": "Drop upper product", "lo_product": "Drop lower product",
    "both_product": "Drop both", "upper_curvature": "Gate tangent",
}
LABELS.update({"random"+str(i): "Random "+str(i+1) for i in range(5)})
LABELS.update({"omit"+str(i): "Omit M"+str(i) for i in range(18, 24)})
CONTRASTS = [("256", "lower"), ("256", "add"), ("256", "fold"), ("256", "matched"),
             ("256", "up_product"), ("256", "lo_product"), ("all", "without"), ("all", "256")]


def evaluate(c):
    x, z = c.lower.run(N, B)
    yield "lower", x
    for code, options in (("fold", dict(fold=True)), ("linear", dict(linear=True)),
                          ("up_fixed", dict(vary_rms=False)), ("up_product", dict(multiply=False)),
                          ("upper_curvature", dict(curved=False))):
        yield code, c.finish(z, **options)[0]
    for i in c.layers:
        yield "omit"+str(i), c.finish(z, omit=(i,))[0]
    low = [("cut", dict(cut=True)), ("input0", dict(heads=(0,))), ("input1", dict(heads=(1,))),
           ("relay", dict(through_first=True)), ("two", dict(omit=c.lower.layers[1:-1])),
           ("lo_fixed", dict(vary_rms=False)), ("lo_product", dict(multiply=False))]
    for code, opts in low:
        yield code, c.run(N, B, lower=opts)[0]
    yield "both_product", c.run(N, B, lower=dict(multiply=False), multiply=False)[0]
    for code in ("add", "mixed", "skip"):
        yield code, c.run(N, B, inputs=code)[0]
    a = c.run(N, B, lower=dict(heads=()))[0]
    b = c.run(N, B, lower=dict(left=False))[0]
    yield "late_sum", a+b-c.a["offset"]


def assess(k, f, bg, plans, partial):
    label = name(k, f, bg)
    obj = read("late_"+label)
    base = read(label)
    upper = read("suffix_"+label)
    for key in ("meta", "bs", "site", "cases", "reference"):
        assert obj[key] == base[key]
    assert obj["label"] == label and base["cases"] == CASES.tolist()
    assert obj["selected"] == {str(i): ids for i, ids in plans[str(PRIMARY)].items()}
    c = load(DATA/("late_"+label+".npz"))
    assert np.array_equal(coordinates(plans[str(PRIMARY)]), c.keys)
    assert c.lower.layers[-1] == SITES[k][1]
    with np.load(DATA/(label+".npz"), allow_pickle=False) as early:
        assert set(early.files) == set(c.lower.a)
        assert all(np.array_equal(early[key], c.lower.a[key]) for key in early.files)
    assert obj["tangent_error"] < 1.e-5 and max(obj["errors"].values()) < 1.e-7
    assert all(np.isfinite(v).all() for v in c.a.values())
    assert set(obj["settings"]) == set(plans)
    scores = {q: np.array(v) for q, v in obj["settings"].items()}
    y, act = c.run(N, B)
    assert act.shape == (810, 256) and np.isfinite(act).all()
    assert np.max(np.abs(y-scores[str(PRIMARY)])) < 1.e-7
    assert np.array_equal(y.argmax(1), scores[str(PRIMARY)].argmax(1))
    assert np.array_equal(c.predict(N, B), y.argmax(1))
    for q, val in evaluate(c):
        assert q not in scores
        scores[q] = val
    assert np.max(abs(scores["lower"]-base["score"])) < 1.e-7
    assert np.max(abs(c.run(N[:8], B[:8], lower={"left": False, "heads": ()})[0]-c.a["offset"])) < 1.e-7
    digits = base["meta"]["digits"]
    def decode(ids):
        return np.array([digits.index(x) if x in digits else -1 for x in ids])
    native = decode(upper["trials"]["full_only_mlp"]["ids"])
    live = decode(upper["trials"]["full"]["ids"])
    joint = decode(base["joint"]["ids"])
    reference = scores["all"]
    ref = reference.argmax(1)
    energy = np.square(reference[LONG]-c.a["offset"]).sum()
    results = {}
    correct = {}
    for code, z in scores.items():
        assert z.shape == (810, 10) and np.isfinite(z).all()
        pred = z.argmax(1)
        correct[code] = (pred == TRUTH)[LONG]
        obs = results[code] = stats(pred, ref, native)
        obs.update(live=count((pred == live) & LONG), joint=count((pred == joint) & LONG),
                   fit=float(1.-np.square((z-reference)[LONG]).sum()/energy))
    left, ix = np.unique(N[LONG], return_inverse=True)
    weights = np.random.default_rng(65188).multinomial(len(left), np.ones(len(left))/len(left), 10000)
    den = weights @ np.bincount(ix)
    changes = {}
    for a, b in CONTRASTS:
        v = correct[a].astype(int)-correct[b]
        p = weights @ np.bincount(ix, weights=v)/den
        changes[a+"-"+b] = dict(wins=count(v > 0), losses=count(v < 0), difference=float(v.mean()),
                               ci=np.quantile(p, [.025, .975]).tolist())
    print(label, {k: results[k]["hit"] for k in ("lower", "all", "256", "128", "512", "fold", "linear",
                   "matched", "without", "add", "lo_product", "up_product")}, flush=True)
    return dict(outcomes=results, changes=changes, errors=obj["errors"], tangent=obj["tangent_error"],
                check=int(count((ref == native) & LONG)))


def save(tag, rows):
    s = "".join(" & ".join(map(str, cells)) + r" \\" + "\n" for cells in rows)
    (ROOT.parent / "tables" / ("late_"+tag+".tex")).write_text(s)


def render(data):
    sizes, checks, gains, blocks = [], [], [], []
    for key in SITES:
        model = "2.5" if key == "q25" else "3.5"
        item = data[key]
        rows = []
        for i, values in item["selected"].items():
            blocks.append([model, i, len(values), item["matched_overlap"][str(i)]])
        for code, title in LABELS.items():
            if code not in item["runs"]["original_small"]["outcomes"]:
                continue
            row = [title]
            for z in item["runs"].values():
                a = z["outcomes"][code]
                row.extend([a[j] for j in ("hit", "match", "agree", "short")])
            rows.append(row)
        save(key, rows)
        for fmt in PROMPTS:
            for bg in BACKGROUNDS:
                v = item["runs"][fmt+"_"+bg]
                stats = v["outcomes"]
                first = [model, "O" if fmt == "original" else "F", "24" if bg == "small" else "86"]
                sizes.append(first+[stats[str(n)]["hit"] for n in [*SIZES, "all"]])
                checks.append(first+[f"{q*1.e13:.2f}" for q in v["errors"].values()]+
                             [v["check"]]+[f"{stats[q]['fit']:.3f}" for q in ("lower", "256", "fold", "matched")]+
                             [stats["256"][q] for q in ("live", "joint", "both")])
                row = first[:]
                for contrast in ("256-lower", "256-add", "256-matched"):
                    info = v["changes"][contrast]
                    row.extend([info["wins"], info["losses"], *[f"{q*100:.1f}" for q in info["ci"]]])
                gains.append(row)
    save("counts", blocks)
    save("sizes", sizes)
    save("fit", checks)
    save("gains", gains)


def main(partial):
    data = {}
    for k in SITES:
        label = "late_"+name(k, "original", "small")
        if partial and not (DATA/(label+".json.gz")).exists():
            continue
        original = read(label)["ranking"]
        assert original["dev"] == np.flatnonzero(TRAIN[N-10]).tolist()
        assert original["relative_error"] < 1.e-5
        plans = select_channels(SITES[k][1], original["scores"])
        primary = plans[str(PRIMARY)]
        overlap = {str(i): len(set(v)&set(plans["matched"][i])) for i, v in primary.items()}
        print(k, "counts", {i: len(t) for i, t in primary.items()}, "overlap", overlap)
        rec = data[k] = dict(runs={}, selected=primary, matched_overlap=overlap, fd=original["relative_error"])
        for f in PROMPTS:
            for bg in BACKGROUNDS:
                path = DATA/("late_"+name(k, f, bg)+".json.gz")
                if partial and not path.exists():
                    continue
                rec["runs"][f+"_"+bg] = assess(k, f, bg, plans, partial)
    if not partial:
        render(data)
    (ROOT/"late_results.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)

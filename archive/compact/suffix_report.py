"""Audit every suffix ablation and identify where an additive sum stops matching."""
import json
import sys

import numpy as np

from suffix_plan import INPUTS, TRACK, settings, stages
from plan_compact import BACKGROUNDS, DATA, PROMPTS, ROOT, SITES, name, read
sys.path.insert(0, str(ROOT))
from report import CASES, LONG, N, SHORT, TRUTH, count, stats

LABELS = dict(zip(INPUTS, ("Full", "Add", "Mixed", "Size", "Left", "Right", "Skip",
              "First head", "Second head", "Cut first", "Cut all", "Relay", "Two", "No product",
              "Fixed norm", "Tangent")))


def assess(key, p, bg):
    tag = name(key, p, bg)
    base = read(tag)
    obj = read("suffix_" + tag)
    assert obj["meta"] == base["meta"] and obj["bs"] == base["bs"]
    assert obj["reference"] == base["reference"] and obj["cases"] == base["cases"] == CASES.tolist()
    assert obj["plans"] == settings(key) and obj["stages"] == stages(key)
    assert set(obj["trials"]) == set(settings(key))
    assert set(obj["curves"]) == set(TRACK) | {"late_add"}
    digits = np.asarray(base["meta"]["digits"])
    def check(t):
        y, scores = np.asarray(t["ids"]), np.asarray(t["logits"])
        assert y.shape == (810,) and scores.shape == (810, 10)
        assert y.min() >= 0 and np.isfinite(scores).all()
        mask = np.isin(y, digits)
        assert np.array_equal(y[mask], digits[scores.argmax(1)[mask]])
        return np.where(mask, scores.argmax(1), -1)

    ref = check(obj["trials"]["full"])
    joint = check(base["joint"])
    curves, plans = obj["curves"], obj["trials"]
    assert curves["sum"]["start"] == curves["late_add"]["start"]
    for label in (*TRACK, "late_add"):
        assert list(curves[label]) == stages(key)
        if label != "late_add":
            assert curves[label][obj["stages"][-1]] == plans[label]
    previous = base["replay"]["reduced"]
    assert previous["ids"] == plans["full"]["ids"] and previous["logits"] == plans["full"]["logits"]
    assert curves["full"]["start"]["ids"] == previous["direct"]
    assert curves["full"]["start"]["logits"] == previous["direct_logits"]

    def evaluate(record):
        y = check(record)
        v = stats(y, ref, joint)
        v["nondigit"] = count((y < 0) & LONG)
        v["short_nondigit"] = count((y < 0) & SHORT)
        return v
    out = dict(trials={k: evaluate(v) for k, v in plans.items()},
               curves={k: {j: evaluate(z) for j, z in g.items()} for k, g in curves.items()},
               contrasts={})
    assert out["trials"]["full"]["match"] == 398
    side = dict(plans, late_add=curves["late_add"][stages(key)[-1]],
                direct=curves["full"]["start"])
    left, ix = np.unique(N[LONG], return_inverse=True)
    rng = np.random.default_rng(92170)
    sample = rng.multinomial(len(left), np.ones(len(left))/len(left), 10000)
    den = sample @ np.bincount(ix)
    for k, v in side.items():
        a, b = np.array(plans["full"]["ids"]), np.array(v["ids"])
        s = check(v)
        delta = (ref == TRUTH).astype(int)[LONG]-(s == TRUTH)[LONG]
        boot = (sample@np.bincount(ix, weights=delta))/den
        out["contrasts"][k] = dict(wins=count(delta > 0), losses=count(delta < 0),
                         match=count((a == b) & LONG), diff=float(delta.mean()),
                         ci=np.quantile(boot, [.025, .975]).tolist())
    print(tag, *[(k, out["trials"][k]["hit"]) for k in ("full", "sum", "size", "skip",
                              "cut", "both", "full_only_mlp", "full_only_attention")])
    for code in ("full", "sum", "late_add"):
        print(code, [g["hit"] for g in out["curves"][code].values()])
    return out


def save(tag, rows):
    p = ROOT.parent / "tables" / ("suffix_"+tag+".tex")
    p.write_text("".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows))


def render(data):
    changes, effects = [], []
    for model in SITES:
        short = "2.5" if model == "q25" else "3.5"
        values = []
        for fmt in PROMPTS:
            for k in BACKGROUNDS:
                v = data[name(model, fmt, k)]
                values.append(v)
                meta = [short, "O" if fmt == "original" else "F", "24" if k == "small" else "86"]
                row = meta[:]
                for q in ("sum", "size", "late_add"):
                    t = v["contrasts"][q]
                    row.extend([t["wins"], t["losses"], *[f"{w*100:.1f}" for w in t["ci"]]])
                changes.append(row)
        header = []
        for q in INPUTS:
            row = [LABELS[q]]
            for v in values:
                m = v["trials"][q]
                row.extend([m["hit"], v["contrasts"][q]["match"], m["agree"], m["short"]])
            header.append(row)
        save(model + "_inputs", header)
        body = []
        for j in stages(model):
            row = ["Input" if j == "start" else j]
            for v in values:
                row.extend([v["curves"][k][j]["hit"] for k in ("full", "sum", "late_add")])
            body.append(row)
        save(model + "_curve", body)
        n = SITES[model][1]
        for target, label in [("", "Live"), ("_only_mlp", "MLPs"), ("_only_attention", "Attention")] + [
                (opt+str(j), title+str(j)) for j in range(n+1, 24) for opt, title in
                (("_attention", "Hold A"), ("_mlp", "Hold M"), ("_only", "Only M"))]:
            row = [short, label]
            for v in values:
                row.extend([v["trials"][k+target]["hit"] for k in ("full", "sum")])
            effects.append(row)
    save("effects", effects)
    save("changes", changes)


def main(partial):
    data = {}
    for model in SITES:
        for fmt in PROMPTS:
            for bg in BACKGROUNDS:
                label = name(model, fmt, bg)
                if partial and not (DATA/("suffix_"+label+".json.gz")).is_file():
                    continue
                data[label] = assess(model, fmt, bg)
    if not partial:
        render(data)
    (ROOT / "suffix_results.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)

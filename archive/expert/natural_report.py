"""Allocate the Qwen4 margin response for two sources and two prefixes."""
import json
import sys

import numpy as np

from joint_report import sampling
from mixed_plan import BRANCHES, CUTS, SITES, SUBSETS
from mixed_report import LABELS, assess, insertion
from natural_plan import ANCHORS, STATES, FACTORS, WRITES, OBSERVED, PANELS, inputs
from plan import ROOT, DATA, PROMPTS, grid, table


def evaluate(obj, panel, tag):
    indices, f, g = inputs(panel)
    src = table("disentangle_"+tag)
    assert obj["bs"] == 80 and obj["window"] == 6 and obj["panel"] == panel and obj["tag"] == tag
    assert obj["meta"] == src["meta"] and obj["index"] == indices.tolist() and obj["targets"] == g.tolist()
    batches = obj["groups"]
    assert len(batches) == (len(f)+479)//480
    if panel == "means":
        src = table("mixed_"+tag)
        for i, p in enumerate(batches):
            for k in ("predictions", "norms", "error"):
                assert p[k] == src["groups"][i][k]
    left = np.array(grid())[indices, 0]
    report = sampling(left)
    digits = np.array(obj["meta"]["digits"])
    ids, z, winners = {}, {}, {}
    norm = {k: np.concatenate([p["norms"][k] for p in batches]) for k in SITES}
    assert all(v.shape == (len(f),) and np.isfinite(v).all() and np.min(v) >= 0 for v in norm.values())
    assert max(p["error"] for p in batches) < 1.e-4
    conditions = dict(predictions=[*BRANCHES, *CUTS, *SUBSETS],
                      probe=[a+"_"+v+"_"+q for a in ANCHORS for v in STATES for q in FACTORS]
                      +["restore"+str(i) for i in range(8)])
    for key, names in conditions.items():
        assert all(set(p[key]) == set(names) for p in batches)
        for name in names:
            for field, dest in (("ids", ids), ("scores", z)):
                y = dest[name] = np.concatenate([p[key][name][field] for p in batches])
                if panel == "donors" and name in BRANCHES:
                    assert np.array_equal(y, src["results"][field][OBSERVED[name]][:len(f)])
            assert ids[name].shape == (len(f),) and z[name].shape == (len(f), 10) and np.isfinite(z[name]).all()
            d = z[name].argmax(-1)
            numeric = np.isin(ids[name], digits)
            assert np.array_equal(digits[d[numeric]], ids[name][numeric])
            winners[name] = np.where(numeric, d, -1)

    def same(a, b):
        assert np.array_equal(ids[a], ids[b]) and np.array_equal(z[a], z[b]), (a, b)
    same("restore7", "both")
    same("restore0", "drop_m38")
    same("mask15", "both")
    same("mask0", "m39")
    same("mask7", "drop_m39")
    same("a38", "drop_a38")
    for anchor in ANCHORS:
        for v in STATES:
            same(anchor+"_"+v+"_active", v)
        for factor in FACTORS:
            same(anchor+"_"+anchor+"_"+factor, anchor)
    z["additive"] = z["x"]+z["v"]-z["old"]
    winners["additive"] = z["additive"].argmax(1)
    j = np.arange(len(f))

    def gap(k):
        return z[k][j, g]-z[k][j, f]
    margins = {k: gap(k) for k in conditions["predictions"]+["additive"]}
    stats = assess(left, f, g, {k: winners[k] for k in margins}, margins, norm)
    final = gap("mask0")-gap("additive")
    components = {}
    for a in ANCHORS:
        def contrast(name):
            baseline, x, v, mix = [gap(a+"_"+k+"_"+name) for k in STATES]
            return mix-x-v+baseline
        gaps = np.stack([contrast(k) for k in FACTORS])
        assert np.array_equal(gaps[3], final)
        nn, gw = insertion(gaps)
        assert np.max(np.abs(nn+gw+gaps[0]-final)) < 1.e-8
        components[a] = {k: report(v) for k, v in dict(fixed=gaps[0], absolute=abs(gaps[0]), gain=nn, gate=gw,
                                                            total=final).items()}
    outcomes = np.stack([gap("restore"+str(j)) for j in range(8)])
    total = outcomes[-1]-outcomes[0]
    assert np.array_equal(total, gap("both")-gap("drop_m38"))
    terms = dict(zip(WRITES, insertion(outcomes)))
    terms.update(first=outcomes[1]-outcomes[0], last=outcomes[-1]-outcomes[-2], total=total)
    effect = {k: report(v) for k, v in terms.items()}
    print(panel, tag, [stats["effects"][k]["hits"] for k in ("x", "v", "additive", "both", "drop_m38")])
    for d in (stats["contribution"]["logits"], *components.values(), effect):
        print({k: round(v[0], 4) for k, v in d.items()})
    return dict(overview=stats, mixer=components, transfer=effect,
                margins=[report(x) for x in outcomes],
                hits=[int((winners["restore"+str(i)] == g).sum()) for i in range(8)])


def save(name, rows):
    (ROOT.parent/"tables"/("natural_"+name+".tex")).write_text(
        "".join(" & ".join(map(str, r))+r" \\"+"\n" for r in rows))


def render(data):
    overview, pieces, mixer, response, subs = [], [], [], [], []

    def fmt(v):
        return f"{v:.3f}"
    for panel in PANELS:
        for tag, d in data[panel].items():
            lead = ["Donor" if panel == "donors" else "Mean", "O" if tag == "original" else "F"]
            s = d["overview"]
            if panel == "donors":
                for k in LABELS:
                    item = s["effects"][k]
                    overview.append([lead[1], LABELS[k], item["hits"], item["old"], fmt(item["mean"]),
                                     item["gained"], item["lost"], *[fmt(w) for w in item["delta"]]])
            for k, v in s["contribution"]["logits"].items():
                pieces.append([*lead, k.capitalize() if k in ("final", "total") else k.upper(),
                               *[fmt(t) for t in v], *[f"{t:.1f}" for t in s["contribution"]["points"][k]]])
            for k, term in d["mixer"].items():
                mixer.append([*lead, "Old" if k == "old" else "Add", fmt(term["fixed"][0]), fmt(term["absolute"][0]),
                              *[fmt(t) for v in ("gain", "gate") for t in term[v]], fmt(term["total"][0])])
            for k, v in d["transfer"].items():
                response.append([*lead, k.capitalize() if k in ("first", "last", "total") else k.upper(), *map(fmt, v)])
            for m, (hits, margin) in enumerate(zip(d["hits"], d["margins"])):
                subs.append([*lead, *((m >> j) & 1 for j in range(3)), hits, *map(fmt, margin)])
    for label, lines in (("overview", overview), ("pieces", pieces), ("mixer", mixer),
                         ("response", response), ("subset", subs)):
        save(label, lines)


def main():
    data = {panel: {} for panel in PANELS}
    for tag in PROMPTS:
        for panel in PANELS:
            key = "natural_"+panel+"_"+tag
            if "--partial" in sys.argv and not (DATA/(key+".json.gz")).is_file():
                continue
            data[panel][tag] = evaluate(table(key), panel, tag)
    if all(len(d) == len(PROMPTS) for d in data.values()):
        render(data)
    (ROOT/"natural_results.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

"""Estimate where the two assignments interact using recomputation and frozen changes."""
from itertools import permutations
import json
import sys

import numpy as np

from joint_report import count, sampling
from mixed_plan import BRANCHES, CUTS, INNER, SITES, SUBSETS, assignments
from plan import DATA, PROMPTS, ROOT, grid, table

LABELS = dict(old="Original", x="Expert", v="Lag", additive="Add logits", both="Both",
              convolution="Convolved V", core="Core", gated="Gated",
              **{j: j.upper() for j in SITES}, **{"drop_"+j: "Omit "+j.upper() for j in SITES})


def insertion(scores):
    """Average over all orders and enforce the identity row by row."""
    assert scores.ndim == 2 and scores.shape[0] in (4, 8, 16)
    size = scores.shape[0].bit_length()-1
    terms = np.zeros((size, scores.shape[1]), dtype=float)
    orders = list(permutations(range(size)))
    for perm in orders:
        m = 0
        for i in perm:
            after = m | (1 << i)
            terms[i] += scores[after]-scores[m]
            m = after
    terms /= len(orders)
    assert np.max(np.abs(terms.sum(0)-(scores[-1]-scores[0]))) < 1.e-8
    return terms


def assess(left, f, g, digit, margin, norms):
    report = sampling(left)
    target = {k: v == g for k, v in digit.items()}
    joint = target["both"]
    result = {}
    for k, hits in target.items():
        m = margin[k]
        result[k] = dict(hits=count(hits), old=count(digit[k] == f), other=count(digit[k] < 0),
                         equal=count(digit[k] == digit["both"]), gained=count(hits & ~joint),
                         lost=count(joint & ~hits), mean=float(m.mean()), delta=report(m-margin["both"]),
                         points=report(100.*hits-100.*joint))
    changes, error = {}, {}
    for field, values in (("logits", margin), ("points", {k: 100.*x for k, x in target.items()})):
        matrix = np.stack([values[s] for s in SUBSETS])
        mixer = matrix[0]-values["additive"]
        term = {"final": mixer, **dict(zip(SITES, insertion(matrix)))}
        full = values["both"]-values["additive"]
        error[field] = float(np.max(np.abs(full-sum(term.values()))))
        assert error[field] < 1.e-8
        term["total"] = full
        changes[field] = {k: report(v) for k, v in term.items()}
    return dict(n=len(g), left=len(np.unique(left)), effects=result, contribution=changes,
                energy={k: float(np.sqrt((v*v).mean())) for k, v in norms.items()}, error=error)


def collect(tag):
    src = table("mixed_"+tag)
    original = table("joint_"+tag)
    rows, c, f, g, never = assignments()
    assert src["tag"] == tag and src["meta"] == original["meta"]
    assert src["inputs"] == original["index"] == rows.tolist()
    assert src["columns"] == c.tolist() and src["targets"] == g.tolist()
    assert src["bs"] == 80 and src["window"] == 6
    groups = src["groups"]
    assert len(groups) == 6 and all(p["error"] < 1.e-4 for p in groups)
    norm = {k: np.concatenate([p["norms"][k] for p in groups]) for k in SITES}
    assert all(v.shape == (2786,) and np.isfinite(v).all() and np.min(v) >= 0 for v in norm.values())
    digits = np.array(src["meta"]["digits"])
    observed = {}
    score = {}
    expected = set(BRANCHES) | set(CUTS) | set(SUBSETS)
    assert all(set(p["predictions"]) == expected for p in groups)
    for name in [*BRANCHES, *CUTS, *SUBSETS]:
        def array(field):
            return np.concatenate([p["predictions"][name][field] for p in groups])
        ids = array("ids")
        z = score[name] = array("scores")
        assert ids.shape == (len(g),) and z.shape == (len(g), 10) and np.isfinite(z).all()
        if name in BRANCHES:
            a, b = BRANCHES[name]
            for field, actual in (("ids", ids), ("scores", z)):
                reference = np.asarray(original["results"][field])[a*g, b*g, c]
                assert np.array_equal(actual, reference)
        d = z.argmax(1)
        valid = np.isin(ids, digits)
        assert np.array_equal(digits[d[valid]], ids[valid])
        observed[name] = np.where(valid, d, -1)
    for a, b in (("mask0", "m39"), ("mask15", "both"), ("mask7", "drop_m39"), ("a38", "drop_a38")):
        assert np.array_equal(score[a], score[b]) and np.array_equal(observed[a], observed[b])
    score["additive"] = score["x"]+score["v"]-score["old"]
    observed["additive"] = score["additive"].argmax(1)
    j = np.arange(len(g))
    margin = {k: y[j, g]-y[j, f] for k, y in score.items()}
    n = np.array(grid())[rows[c], 0]
    data = {}
    for label, panel in (("all", np.ones(len(c), bool)), ("never", never)):
        def subset(x):
            return {k: a[panel] for k, a in x.items()}
        data[label] = assess(n[panel], f[panel], g[panel], subset(observed), subset(margin), subset(norm))
        obj = data[label]
        print(tag, label, len(g[panel]), {k: (v["hits"], round(v["mean"], 2)) for k, v in
              obj["effects"].items() if not k.startswith("mask")})
        print(tag, label, {k: round(v[0], 3) for k, v in obj["contribution"]["logits"].items()})
    return dict(cases=data, maximum=float(max(p["error"] for p in groups)))


def save(name, rows):
    (ROOT.parent/"tables"/("mixed_"+name+".tex")).write_text("".join(" & ".join(map(str, row))+r" \\"+"\n"
                                                                  for row in rows))


def render(results):
    # The two twelve-column tables group by panel before prefix.
    panels = [(tag, a, pattern, results[tag]["cases"][pattern])
              for a, pattern in (("All", "all"), ("Neither", "never")) for tag in PROMPTS]
    assert [r["n"] for _, _, _, r in panels] == [2786, 2786, 818, 818]
    summary, details, values, subsets = [], [], [], []
    for k, title in LABELS.items():
        summary.append([title, *[v for _, _, _, p in panels for e in [p["effects"][k]]
                         for v in (e["hits"], e["old"], f'{e["mean"]:.2f}')]])
    for i, k in enumerate(SUBSETS):
        flags = [int((i >> l) & 1) for l in range(4)]
        subsets.append([*flags, *[v for _, _, _, p in panels for e in [p["effects"][k]]
                        for v in (e["hits"], e["old"], f'{e["mean"]:.2f}')]])
    for tag, panel, which, p in panels:
        prefix = ["O" if tag == "original" else "F", panel]
        c = p["contribution"]
        for k in ("final", *SITES, "total"):
            title = {"final": "Final", "total": "Total"}.get(k, k.upper())
            rms = f'{p["energy"][k]:.3f}' if k in SITES else "--"
            values.append([*prefix, title, rms, *[f"{q:.2f}" for q in c["logits"][k]],
                           *[f"{q:.1f}" for q in c["points"][k]]])
        if which == "all":
            for name in CUTS:
                e = p["effects"][name]
                details.append([prefix[0], LABELS[name], e["hits"], e["gained"], e["lost"],
                                *[f"{v:.2f}" for v in e["delta"]], *[f"{v:.1f}" for v in e["points"]]])
    for key, rows in (("main", summary), ("subsets", subsets), ("interval", details), ("share", values)):
        save(key, rows)


def main():
    out = {}
    for tag in PROMPTS:
        if "--partial" in sys.argv and not (DATA/("mixed_"+tag+".json.gz")).is_file():
            continue
        out[tag] = collect(tag)
    if len(out) == len(PROMPTS):
        render(out)
    (ROOT/"mixed_results.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

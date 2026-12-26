"""Recompute the source and matched rank-seven controls for the A38 convolution."""
import json
import sys

import numpy as np

from disentangle_plan import (FACTORS, REMOVE, combined, development, maps, matched,
                               source_plans, test_plans)
from plan import ROOT, DATA, PROMPTS, grid, pairs, table, unpack
from rec_report import score

FACTS = np.asarray(grid())
N, D = FACTS.T
H = N*D//100
SERIES = {"": "V", "one_": "Head 2", "qkv_": "QKV", "base_": "V alone",
          "expert_": "Expert", "both_": "With V"}
SIMPLE = dict(same="Original", full="Exchange", value="Plus V", base_value="V alone")
MODES = dict(give="Give", size="Size", omit="Omit", base="Alone")


def fact_design():
    z = matched()
    a, b, fb, fd, gb, gd = z.T
    assert np.unique(N[a]).shape == (39,) and np.array_equal(N[a], N[b])
    assert (D[a] != D[b]).all() and (H[a] != H[b]).all()
    for i, j, origin in ((fb, fd, a), (gb, gd, b)):
        assert np.array_equal(D[i], D[a]) and np.array_equal(D[j], D[b])
        assert np.array_equal(N[i]*D[i], N[j]*D[j])
        assert np.array_equal(H[i], H[origin])
    for ids in z[:, 2:].T:
        assert (N[ids]//10 != N[a]//10).all() and (N[ids]%10 != N[a]%10).all()
    assert set(z.ravel()).isdisjoint({grid().index(row) for row in REMOVE})
    index, pos = combined()
    assert np.array_equal(index[pos], z[:, :2])
    assert np.array_equal(index[:len(pairs())], pairs())
    assert len(index) == len(set(map(tuple, index))) == 1754
    assert (pos < 1318).sum() == 58
    return z, index, pos


def subset(obs, loc):
    return {k: {label: np.asarray(v)[loc].tolist() for label, v in vals.items()}
            for k, vals in obs.items()}


def within(index, results, digits, select):
    """Estimate factorial contrasts within a direction before resampling left operands."""
    a, b = index[select].T
    left, ids = np.unique(N[a], return_inverse=True)
    mult = np.random.default_rng(812301).multinomial(len(left), np.ones(len(left))/len(left), 10000)
    den = mult@np.bincount(ids)
    def estimate(v):
        samples = (mult@np.bincount(ids, weights=v))/den
        return [float(v.mean()), *np.quantile(samples, [.025, .975]).tolist()]
    rows = np.arange(len(a))
    out = {}
    for code in SERIES:
        group = []
        for label in FACTORS:
            y = np.array(results["ids"][code+label])[select]
            z = np.array(results["scores"][code+label])[select]
            group.append(np.stack([100.*(y == digits[H[b]]), z[rows, H[b]]-z[rows, H[a]]]))
        f, u, v, g = group
        items = {"b": v-f, "d": g-u, "f": u-f, "g": g-v, "digit": ((v-f)+(g-u))/2,
                 "right": ((u-f)+(g-v))/2, "interaction": (g-u)-(v-f), "oppose": v-u}
        out[code] = {label: [estimate(hit), estimate(margin)] for label, (hit, margin) in items.items()}
    return dict(n=len(a), groups=len(left), changes=out)


def geometry(x, index, bases, coefficients):
    a, b = index.T
    change = x[b]-x[a]
    total = np.square(change).sum()
    records = {}
    for code, q in {**bases, "coef_b": None, "coef_h": None}.items():
        if q is not None:
            value = ((change@q)@q.T)
        else:
            t = code[-1]
            ids = D-2 if t == "b" else H-1
            value = coefficients[t][ids[b]]-coefficients[t][ids[a]]
        assert np.isfinite(value).all() and (np.linalg.norm(value, axis=1) > 1.e-12).all()
        dot = np.sum(value*change)
        length = np.square(value).sum()
        records[code] = dict(size=float(np.sqrt(length/total)),
                             cosine=float(dot/np.sqrt(total*length)),
                             fit=float(1-np.square(value-change).sum()/total))
        if q is not None:
            assert abs(dot-length)/total < 1.e-10
    return records


def assess(tag, bases, coefficients):
    item = table("disentangle_"+tag)
    source = table(tag)
    prev = table("lag_"+tag)
    design, index, pos = fact_design()
    assert item["meta"] == prev["meta"] == source["meta"]
    assert item["bs"] == 80 and item["window"] == 12 and item["source"] == tag
    assert item["matches"] == design.tolist() and item["index"] == index.tolist() and item["pos"] == pos.tolist()
    assert item["interventions"] == test_plans() and item["donors"] == source_plans(2)
    digits = np.asarray(item["meta"]["digits"])
    assert np.array_equal(np.asarray(source["obs"]["native"]), digits[H])
    general = item["results"]
    special = item["crossed"]
    for k in ("ids", "scores"):
        assert set(general[k]) == set(test_plans()) and set(special[k]) == set(source_plans(2))
        for name, before in (("same", "same"), ("full", "full"), ("value", "v")):
            assert general[k][name][:1318] == prev["comparison"][k][before]
        for name in SIMPLE:
            assert np.array_equal(np.asarray(general[k][name])[pos], special[k][name])
    x = unpack(item["values"], 4096)
    assert np.isfinite(x).all()
    out = {}
    for label, cols in (("prior", np.arange(1318)), ("matched", pos)):
        rec = out[label] = score(index[cols], subset(general, cols), source, test_plans())
        assert rec["eligible"] == len(cols)
        rec["geometry"] = geometry(x, index[cols], bases, coefficients)
        print(tag, label, {l: rec["arms"][l]["way"] for l in ["full", "value", "give_b", "give_h",
            "give_pure_b", "give_pure_h", "omit_b", "omit_h", "give_coef_b", "give_coef_h"]})
    out["donors"] = score(index[pos], special, source, source_plans(2))
    assert out["donors"]["eligible"] == 494
    out["contrasts"] = {}
    for code, mask in (("all", pos >= 0), ("separate", pos >= len(pairs()))):
        out["contrasts"][code] = within(index[pos], special, digits, mask)
    print(tag, "matched sources", {k: t["way"] for k, t in out["donors"]["arms"].items()})
    print(tag, "factorial", out["contrasts"]["all"]["changes"][""], flush=True)
    return out


def store(label, rows):
    body = "".join(" & ".join(map(str, x))+r" \\"+"\n" for x in rows)
    (ROOT.parent/"tables"/("disentangle_"+label+".tex")).write_text(body)


def title(code):
    if code in SIMPLE:
        return SIMPLE[code]
    mode, label = code.split("_", 1)
    if label.startswith("random"):
        suffix = "R"+str(int(label[-1])+1)
    else:
        suffix = {"b": "B", "h": "H", "mean_b": "Mean B", "mean_h": "Mean H", "pure_b": "Pure B",
                  "pure_h": "Pure H", "pc": "PC", "coef_b": "Coef B", "coef_h": "Coef H"}[label]
    return MODES[mode]+" "+suffix


def tables(data):
    def fmt(r):
        return [r["way"], r["both"], r["base"], f'{r["gap"]:.2f}']
    for group in ("prior", "matched"):
        rows = []
        for code in test_plans():
            row = [title(code)]
            for v in data.values():
                r = v[group]["arms"][code]
                row.extend(fmt(r)+[r["gain"], r["loss"], *[f"{j:.2f}" for j in r["ci"]]])
            rows.append(row)
        store(group, rows)
    rows = []
    for code in source_plans(2):
        if code in SIMPLE:
            label = SIMPLE[code]
        else:
            label = SERIES[code[:-2]]+" $"+code[-2:]+"$"
        row = [label]
        for rec in data.values():
            v = rec["donors"]["arms"][code]
            row.extend(fmt(v)+[v["gain"], v["loss"], *[f"{j:.2f}" for j in v["ci"]]])
        rows.append(row)
    store("sources", rows)
    rows, checks = [], []
    for tag, res in data.items():
        for prefix, name in SERIES.items():
            for sample, panel in (("all", "All"), ("separate", "Other")):
                record = res["contrasts"][sample]
                row = ["O" if tag == "original" else "F", panel, name, record["n"], record["groups"]]
                for code in ("digit", "right", "interaction"):
                    row.extend(f"{x:.2f}" for x in record["changes"][prefix][code][1])
                rows.append(row)
                if not prefix:
                    for code in ("b", "d", "f", "g", "digit", "right", "interaction", "oppose"):
                        x = ["O" if tag == "original" else "F", panel, code.title()]
                        for values in record["changes"][prefix][code]:
                            x.extend(f"{h:.2f}" for h in values)
                        checks.append(x)
    store("effects", rows)
    store("fixed", checks)
    rows = []
    for code in data["original"]["prior"]["geometry"]:
        row = [title("give_"+code).split(" ", 1)[1]]
        for rec in data.values():
            for sample in ("prior", "matched"):
                row.extend(f"{rec[sample]['geometry'][code][m]:.3f}" for m in ("size", "cosine", "fit"))
        rows.append(row)
    store("geometry", rows)


def main(partial):
    _, _, pos = fact_design()
    assert table("delta_original")["rank"]["order"][0] == 2
    x = unpack(table("disentangle_original")["values"], 4096)
    basis, coeff = maps(x[development()])
    cos = np.linalg.svd(basis["b"].T@basis["h"], compute_uv=False)
    print("Subspace cosines", cos)
    data = {}
    for tag in PROMPTS:
        if partial and not (DATA/("disentangle_"+tag+".json.gz")).is_file():
            continue
        data[tag] = assess(tag, basis, coeff)
    if not partial:
        tables(data)
    out = {"overlap": cos.tolist(), "directions": data}
    (ROOT/"disentangle_results.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)

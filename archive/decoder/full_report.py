"""Match independently generated predictions to the two prior GPU studies."""

import gzip
import json
from math import prod

import numpy as np

from replay_full import ROOT, grid, panel, OUT
from from_weights import PREFIX
from upper_cpu import DIGEST, REV

BASE = ROOT.parent
GRID = {"clean":"Original", "target":"Alternative", "7":"H7", "8":"H8",
        "78":"Both", "other":"Other twelve", "post16":"After 16",
        "post16_later78":"After 16 and later reads", "M0":"First MLP",
        "M0_block":"First MLP, restore both", "block":"Restore M20",
        "only":"Only to M20", "direct":"Direct to M20", "subtract":"Subtract direct"}
BOUND = {"clean":"Original", "15":"Early", "restore7":"Restore H7",
         "restore8":"Restore H8", "restore78":"Restore both", "delayA":"Delay past attention",
         "recoverA":"Rescue at attention", "A":"New after attention",
         "delay16":"Delay past block", "recover16":"Rescue after block",
         "16":"New after block"}


def raw(name, section="circuit"):
    d = json.loads(gzip.decompress((BASE/section/"data"/(name+".json.gz")).read_bytes()))
    assert d["meta"]["revision"] == REV
    return d


def labels(y):
    return np.array([[int(c)+15 for c in str(int(z))] + [198] for z in y])


def match(x, y):
    return (x == y).all(1)


def old_clean():
    # Apply the original timing panel's ordinary, sham and layout controls.
    x = json.loads((BASE/"extension"/"0_mul.json").read_text())
    z = json.loads((BASE/"extension"/"gpu_trace.json").read_text())
    rows = {tuple(key): row["ids"] for key, row in zip(x["facts"], x["clean"], strict=True)}

    def correct(pair, ids):
        out = [15+int(j) for j in str(prod(pair))]+[198]
        return ids[:len(out)] == out

    valid = []
    for i, c in enumerate(x["cases"]):
        ok = all(correct(a, rows[tuple(a)]) for a in [c["base"], c["local"], *c["donors"]])
        for j in [2*i, 2*i+1]:
            ok &= all(correct(c["base"], x[k][j]["ids"]) for k in ("sham", "matched"))
            ok &= all(correct(c[k], z["clean"][p][j]["ids"]) for p, k in enumerate(("base", "local")))
        valid.append(ok)
    return np.asarray(valid)


def reference(data, timing):
    fp, bf = {}, {}
    if timing:
        names = {"recoverA":"delayA_v78", "recover16":"delay16_v78",
                 **{"restore"+k:"restore_"+k+"_all" for k in ["7","8","78"]}}
        orig = raw("boundary")
        fresh = raw("boundary_fp32")
        assert orig["cases"] == fresh["cases"]
        assert panel() == data["cases"] == [{k:c[k] for k in panel()[0]} for c in fresh["cases"]]
        for key in BOUND:
            bf[key] = orig["arms"][names.get(key,key)]
            fp[key] = fresh["arms"][key]
        left = np.repeat([x["base"][0] for x in data["cases"]], 2)
        right = [d for c in data["cases"] for _, d in c["donors"]]
        baseline = labels(np.repeat([prod(x["base"]) for x in data["cases"]],2))
        targets = labels(left*right)
        partial = labels(np.repeat([x["partial"] for x in orig["cases"]], 2))
        mask = np.repeat(old_clean(), 2)
        mask &= match(np.asarray(fp["clean"])[:,:4], baseline)
        mask &= match(np.asarray(data["clean"]["ids"]), baseline)
    else:
        ps = [list(row) for row in grid()]
        assert data["pairs"] == ps
        left,b,d = np.asarray(ps).T
        baseline,targets,partial = labels(left*b), labels(left*d), None
        mask = match(np.asarray(data["clean"]["ids"]),baseline)
        mask &= match(np.asarray(data["target"]["ids"]),targets)
        f = raw("precision")
        b16 = raw("natural_test")
        dual = raw("paths_test")
        late = raw("specificity")
        m0 = raw("first_original","links")
        m0f = raw("first_fp32","links")
        for y in (f,b16,dual,late,m0,m0f):
            assert y["pairs"] == ps
            g = y["arms"] if "arms" in y else y["ids"]
            for key,target in (("clean",baseline),("target",targets)):
                mask &= match(np.array(g[key])[:,:4],target)
        for key in GRID:
            if key in ("M0","M0_block"):
                name = "stop_both" if key == "M0_block" else key
                fp[key],bf[key] = m0f["ids"][name],m0["ids"][name]
            else:
                fp[key] = f["arms"][key]
                src = dual if key in ("block","only","direct","subtract") else (
                    late if key.startswith("post16") else b16)
                bf[key] = src["arms"][key]
    return fp, bf, mask, targets, baseline, partial


def measure(data, timing=False):
    f,b,mask,target,base,partial = reference(data,timing)
    names = BOUND if timing else GRID
    assert set(data) == set(names) | {"cases" if timing else "pairs"}

    def both(hit):
        return np.all(hit.reshape(-1, 2), axis=1) if timing else hit

    common = both(mask)
    result = dict(all=len(common), common=int(common.sum()), arms={})
    tex = []
    for key, label in names.items():
        y = np.array(data[key]["ids"])
        gap = np.array(data[key]["gap"])
        refs = [np.asarray(ref[key])[:,:4] for ref in (f, b)]
        assert y.shape == target.shape == gap.shape == (320 if timing else 2510,4)
        assert 0 <= y.min() and y.max() < 151936
        assert np.isfinite(gap).all() and gap.min() >= 0
        # "Original" scores the original answer only on the grid.
        goal = base if not timing and key == "clean" else target
        hits = [both(match(z,goal)) for z in (y,*refs)]
        row = dict(all=[int(s.sum()) for s in hits], common=[int((s&common).sum()) for s in hits])
        if timing:
            row["partial"] = [int(both(match(z,partial)).sum()) for z in (y,*refs)]
        for kind,ref in zip(("float","bf"),refs):
            assert ref.shape == y.shape
            differ = y != ref
            ii = np.flatnonzero(differ.any(1))
            first = np.argmax(differ[ii],axis=1)
            row[kind] = dict(agree=int((~differ.any(1)).sum()),
                error=int((~differ.any(1) & ~match(y,goal)).sum()),
                divergent=ii.tolist(),
                first_gap=float(np.median(gap[ii,first])) if len(first) else None)
        result["arms"][key] = row
        tex.append([label,*row["all"],*row["common"],row["float"]["agree"],
                    row["bf"]["agree"],row["float"]["error"],row["bf"]["error"]])
    if not timing:
        result["post_first"] = int(np.sum(np.array(data["post16"]["ids"])[:,0] ==
                                          np.array(data["target"]["ids"])[:,0]))
    else:
        result["recovered"] = int((common & both(match(np.array(data["15"]["ids"]),target))
                                & both(match(np.array(data["recoverA"]["ids"]),target))).sum())
    name = "timing" if timing else "grid"
    lines = [" & ".join(map(str,row))+r" \\" for row in tex]
    (BASE/"tables"/f"from_weights_{name}.tex").write_text("\n".join(lines)+"\n")
    return result


def main():
    data = json.loads(gzip.decompress(OUT.read_bytes()))
    info = data["meta"]
    assert info["sha256"] == DIGEST and info["revision"] == REV and info["prefix"] == PREFIX
    check = json.loads((ROOT/"data"/"from_weights_check.json").read_text())
    assert check["revision"]==REV and check["sha256"]==DIGEST
    assert check["prompt_count"]==891 and check["logits"]==8*4*151936
    assert 0 <= min(check["max_logit_errors"]) <= max(check["max_logit_errors"]) < .003
    summary = dict(max_error=max(check["max_logit_errors"]), grid=measure(data["grid"]),
                   timing=measure(data["timing"],True))
    (ROOT/"full_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    for tag in ("grid","timing"):
        q = summary[tag]
        print(tag,q["common"],q["all"],q.get("post_first",q.get("recovered")))
        for key,v in q["arms"].items():
            print(key,v["all"],v["common"],v["float"]["agree"],v["bf"]["agree"])


if __name__ == "__main__":
    main()

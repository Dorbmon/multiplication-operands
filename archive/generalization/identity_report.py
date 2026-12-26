"""Verify the layer recombinations and score every source assignment."""
import gzip
import json
import sys
import numpy as np
from identity_plan import (ROOT, DATA, LABEL, DEPTH, hypotheses, rows, values, outputs, ranking, select)
from across_report import columns, unpack


def verify(which, obj, model):
    assert obj["cases"] == rows(which)
    k = obj["chosen"]
    assert k == (None if which == "screen" else select(model))
    assert obj["masks"] == hypotheses(which, k)
    names = ["base", "alt", "goal", "zero", "full", *obj["masks"]]
    if which != "screen":
        names += ["pair_"+t for t in obj["masks"]]
    assert names == obj["names"]
    prev, ids, digits = unpack(model)
    assert obj["meta"] == prev["meta"]
    assert obj["mode"] == which
    n = len(rows(which))
    for j, item in enumerate(obj["data"]):
        assert np.shape(item["ids"]) == (len(names), min(n-obj["bs"]*j, obj["bs"]), 5)
    seq = np.concatenate([item["ids"] for item in obj["data"]], 1)
    scores = np.concatenate([item["scores"] for item in obj["data"]], 2).transpose(1, 2, 0, 3)
    assert scores.shape == (len(names), n, 5, 11) and np.all(np.isfinite(scores))
    possible = np.isin(seq, digits)
    assert np.array_equal(digits[scores.argmax(-1)][possible], seq[possible])
    for a in (seq, scores):
        assert np.array_equal(a[:2], a[3:5])
    predicted = outputs(obj)
    for t, row in zip(names, seq):
        assert np.array_equal(columns(row, seq[2], digits)[0], predicted[t])
    check = {}
    if which == "screen":
        ix = {(n, b, d): i for i, (n, b, m, d) in enumerate(prev["cases"])}
        for site, ref, use in [("base", "base", 1), ("alt", "base", 2),
                               ("goal", "target", 1), ("first", "long", 1), ("second", "long", 2)]:
            index = [ix[r[0], r[use], r[3]] for r in obj["cases"]]
            orig = ids[ref][index]
            count = int(np.count_nonzero(np.any(seq[names.index(site)] != orig, axis=1)))
            same = columns(seq[names.index(site)], orig, digits)[2]
            check[site] = dict(five=count, answer=int(np.count_nonzero(~same)))
    return predicted, check


def outcomes(z, a, h, target, mask):
    parts = {k: mask & (v == z) for k, v in dict(first=a, second=h, requested=target).items()}
    not_other = np.logical_or.reduce(list(parts.values()))
    parts.update(other=mask & ~not_other, nonstandard=mask & (z < 0))
    return {k: int(v.sum()) for k, v in parts.items()}


def count(x):
    return int(np.count_nonzero(x))


def evaluate(which, chosen, model):
    obj = values(which, model)
    y, audit = verify(which, obj, model)
    n, a, h, d = np.array(obj["cases"]).T
    lo, hi, goal = n*a, n*h, n*d
    alt = ((h == 2) & (d > 3)) if which == "test" else np.ones_like(n, dtype=bool)
    panels = {"all": np.ones_like(n, dtype=bool), "clean": (y["base"] == lo) & (y["alt"] == hi) & (y["goal"] == goal),
              "fair": alt, "long": goal >= 1000, "short": goal < 1000}
    if which != "control":
        panels["both3"] = (n*3 < 1000) & (d > 3)
    else:
        panels["both3"] = n*3 < 1000
    out = dict(audit=audit, panels={})
    if which == "screen":
        out.update(ranking=ranking(obj), chosen=chosen)
    for p, use in panels.items():
        if not use.any():
            continue
        report = out["panels"][p] = dict(n=count(use), inputs=len(np.unique(n[use])),
               scores={key: outcomes(z, lo, hi, goal, use) for key, z in y.items()}, contrasts={})
        names = set(obj["masks"])
        arms = [("", "all")] if which == "screen" else [("", "all"), ("pair_", "pair")]
        for key, label in arms:
            change = {}
            for i, (t, r) in enumerate([("second", "first"), ("only"+str(chosen), "first"),
                                        ("second", "omit"+str(chosen)), ("only"+str(chosen), "second"),
                                        ("omit"+str(chosen), "first")]):
                assert t in names and r in names
                for target, true in [("target", goal), ("first", lo), ("second", hi)]:
                    left, right = y[key+t] == true, y[key+r] == true
                    diff = left.astype(float)-right
                    change[str(i)+"_"+target] = dict(gain=count(left & ~right & use), loss=count(right & ~left & use),
                                                      target=t, ref=r, _diff=diff[use])
            report["contrasts"][label] = change
        _, ix = np.unique(n[use], return_inverse=True)
        freq = np.bincount(ix)
        draws = np.random.default_rng(45801).multinomial(len(freq), np.ones(len(freq))/len(freq), size=10000)
        entries = [r for arm in report["contrasts"].values() for r in arm.values()]
        vals = [r.pop("_diff") for r in entries]
        sums = np.stack([np.bincount(ix, weights=v) for v in vals], axis=1)
        boot = (draws @ sums)/(draws @ freq)[:, None]*100
        for i, r in enumerate(entries):
            ci = np.percentile(boot[:, i], [2.5, 97.5])
            r.update(points=float(100*vals[i].mean()), low=float(ci[0]), high=float(ci[1]))
    return out


def lit(a):
    return [a[k] for k in ["requested", "first", "second", "other"]]


def render(data, chosen, model):
    screen = data["screen"]
    base = screen["panels"]["all"]["scores"]
    rows, obs, contrast = [], [], []
    for i, val in enumerate(screen["ranking"]):
        s, t = str(i), str(i+1)
        cut, add = ("second", "first") if i == DEPTH-1 else ("before"+t, "after"+t)
        rows.append([i, val, *lit(base["only"+s]), *lit(base["omit"+s]),
                     *lit(base[cut])[:2], *lit(base[add])[:2]])
    print("screen", screen["audit"], chosen, screen["ranking"])
    for mode, o in data.items():
        label = {"screen": "Dev.", "test": "1,2", "control": "2,3"}[mode]
        for group in ("all", "pair"):
            if group == "pair" and mode == "screen":
                continue
            arm = "" if group == "all" else "pair_"
            title = "All" if group == "all" else "Pair"
            for panel in ["all", "clean", "fair", "both3"]:
                if mode == "screen" and panel not in ("all", "clean"):
                    continue
                if panel == "fair" and mode != "test":
                    continue
                r = o["panels"][panel]
                x = r["scores"]
                cells = [lit(x[arm+k]) for k in ("first", "second", "only"+str(chosen), "omit"+str(chosen))]
                if panel == "all":
                    print(mode, title, r["n"], cells)
                name = dict(all="All", clean="Clean", fair="Same", both3="Short")[panel]
                obs.append([label, title, name, r["n"], x["base"]["first"], x["alt"]["second"], x["goal"]["requested"],
                            *[z for c in cells for z in c[:2]]])
                if panel not in ("all", "fair"):
                    continue
                for i, test in enumerate(["Difference", "Only", "Omit"]):
                    z = r["contrasts"][group]
                    entries = [z[str(i)+"_"+t] for t in ["target", "first"]]
                    contrast.append([label, title, name, test, *[j for item in entries for j in
                                   [item["gain"], item["loss"], *[f'{item[v]:.1f}' for v in ["points", "low", "high"]]]]])
    for name, entries in dict(scan=rows, results=obs, paired=contrast).items():
        path = ROOT.parent/"tables"/(LABEL[model]+"_"+name+".tex")
        path.write_text("".join(" & ".join(map(str, row))+r" \\"+"\n" for row in entries))



def cross(chosen, model):
    first,second=values("test",model),values("control",model)
    l,r=outputs(first),outputs(second)
    common=np.array(first["cases"])[:,3]>3
    n,a,h,d=np.array(second["cases"]).T
    assert np.array_equal(np.array(first["cases"])[common][:,[0,2,3]],np.stack([n,a,d],1))
    assert np.all(a==2) and np.all(h==3)
    keys=["first","only"+str(chosen),"omit"+str(chosen),"second"]
    out={}
    for mask,sub in [(np.ones_like(n,dtype=bool),"all"), (3*n<1000,"short")]:
        names,inv=np.unique(n[mask],return_inverse=True)
        counts=np.bincount(inv)
        rng=np.random.default_rng(242712)
        draw=rng.multinomial(len(names),np.ones(len(names))/len(names),10000)
        w=draw/(draw@counts)[:,None]
        result=out[sub]=dict(n=int(mask.sum()),levels={})
        for p in ["","pair_"]:
            x=np.stack([l[p+k][common] for k in keys])
            y=np.stack([r[p+k] for k in keys])
            mismatch=int((x[-1,mask]!=y[0,mask]).sum())
            item=result["levels"][p or "all"]=dict(mismatch=mismatch)
            for label,score in [("target",n*d),("one",n)]:
                b=(x==score).astype(float); c=(y==score).astype(float)
                def estimate(z):
                    q=z[mask]
                    lo,hi=np.quantile(w@np.bincount(inv,weights=q)*100,[.025,.975])
                    return dict(net=int(q.sum()),points=100*float(q.mean()),low=float(lo),high=float(hi))
                answer=item[label]={}
                for name,t in [("start1",b),("start2",c),("difference",b-c)]:
                    first_change=t[1]-t[0]
                    second_change=t[3]-t[2]
                    answer[name]=dict(total=estimate(t[3]-t[0]),only=estimate(first_change),
                                      omit=estimate(second_change),interaction=estimate(second_change-first_change))
    return out


def main(model, partial=False):
    if partial and not (DATA/(LABEL[model]+"_screen.json.gz")).exists():
        return
    chosen = select(model)
    out = {}
    for mode in ("screen", "test", "control"):
        if partial and not (DATA/(LABEL[model]+"_"+mode+".json.gz")).exists():
            continue
        out[mode] = evaluate(mode, chosen, model)
    render(out, chosen, model)
    if "control" in out and "test" in out:
        out["cross"]=cross(chosen, model)
    (ROOT/(LABEL[model]+".json")).write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    for key in LABEL:
        print(key)
        main(key, "--partial" in sys.argv)

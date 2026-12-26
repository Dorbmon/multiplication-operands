"""Check cross-model treatments against the saved source values and score exact paths."""
import itertools
import json
import sys
import numpy as np
from bridge_plan import (BLOCKS, DATA, GROUPS, KEYS, NAMES, PAIR, ROOT, ROUTES, SETS, assemble,
                         centered, cosine, digest, donor, load, plans, rows, source, path_for_source)
from scoring import Scores, load as original

LABELS = dict(actual="Actual",actual_both="Actual, both",native="Native",raw="Raw",center="Centered",
              wrong="Offset",perm1="Random 1",perm2="Random 2",perm3="Random 3",switch="Swap",
              span="Span",rest="Complement",words="Letters",scramble="Shuffled",digits="Digits")


def rank(x,y,perm):
    similarity = cosine(centered(x),centered(y))
    scores = sum(similarity[i,a] for i,a in enumerate(perm.T))
    observed = similarity.trace()
    assert abs(scores[0]-observed)<1.e-10
    return dict(hit=int((similarity.argmax(1)==np.arange(9)).sum()),mean=float(observed/9),
                rank=int(np.sum(scores>observed+1.e-9))+1,
                tied=int(np.sum(abs(scores-observed)<=1.e-9)))


def geometry(key):
    v,details = assemble(key)
    permutations = np.array(list(itertools.permutations(range(9))),dtype=np.int16)
    assert len(permutations)==362880
    for j,t in enumerate(details):
        h = t["group"]
        z = v[:,BLOCKS.index(t["layer"]),:,h,:].astype(float)
        spec = t["digits"] = {name:rank(z[SETS.index(name)],z[0],permutations)
                              for name in ("raw","words","scramble","digits")}
        t["direct"] = float(np.sum(z[0]*z[1])/(np.linalg.norm(z[0])*np.linalg.norm(z[1])))
    return v,details


def rounding(values):
    # bfloat16 round-to-nearest, ties-to-even on finite float32 numbers.
    assert values.dtype==np.float32 and np.isfinite(values).all()
    b = values.view("u4")
    return ((b+0x7fff+((b>>16)&1))>>16).astype("u2").view("i2")


def assess(key,bank):
    obs = load(key)
    assert obs["rows"]==rows() and obs["key"]==key
    assert obs["meta"]==source(key)[2]["meta"] and obs["source"]=={k:digest(k) for k in KEYS}
    assert obs["plans"]==json.loads(json.dumps({n:[vars(t) for t in v] for n,v in plans().items()}))
    assert np.array_equal(np.array(obs["values"]),rounding(bank))
    test = original(key+"_test")
    assert test["meta"]==obs["meta"] and test["pairs"]==rows()
    assert test["selection"]["19"]["order"][:2]==list(PAIR)
    assert test["selection"]["19"]["receiver"]==23
    parts = obs["results"]
    names = ["reference","target","clean",*plans()]
    for j,t in enumerate(parts):
        assert list(t)==names and len(t["target"]["ids"])==len(rows()[j*obs["bs"]:(j+1)*obs["bs"]])
    def join(field):
        return {k:np.concatenate([z[k][field] for z in parts]) for k in names}
    ids,z = join("ids"),join("logits")
    choices = np.array(obs["meta"]["digits"])
    for k in ids:
        assert ids[k].shape==(200,4) and z[k].shape==(200,10) and np.isfinite(z[k]).all()
        allowed = np.isin(ids[k][:,0],choices)
        assert np.array_equal(ids[k][allowed,0],choices[z[k][allowed].argmax(1)])
    for data in ids,z:
        assert np.array_equal(data["sham"],data["reference"])
        assert np.array_equal(data["identity"],data["reference"])
        assert np.array_equal(data["actual"],data["replay"])
        for name in ["clean","later"]:
            assert np.array_equal(data["reference"][:,0] if data is ids else data["reference"],
                                  data[name][:,0] if data is ids else data[name])
    measure = Scores(dict(meta=obs["meta"],pairs=rows(),heads=test["heads"],ids=ids,digit_logits=z))
    assert measure.native_first.all()
    assert not measure.hits["reference"][measure.ok].any()
    out = {}
    for name,mask in [("all",np.ones(len(rows()),bool)),("clean",measure.ok)]:
        keys,ix = np.unique(measure.n[mask],return_inverse=True)
        weights = np.random.default_rng(905811).multinomial(len(keys),np.repeat(1/len(keys),len(keys)),10000)
        ratios = 100*weights/(weights@np.bincount(ix))[:,None]
        first = {k:int(v[mask].sum()) for k,v in measure.first.items()}
        exact = {k:int(v[mask].sum()) for k,v in measure.hits.items()}
        scores = {k:float(v[mask].mean()) for k,v in measure.values.items()}
        group = out[name] = dict(n=int(mask.sum()),left=len(keys),first=first,exact=exact,
                                 digit_margin=scores,comparisons={})
        for j in ROUTES:
            for a,b in [("raw","native"),("raw","center"),("center","wrong"),("center","switch"),
                        ("center","perm1"),("center","perm2"),("center","perm3"),("words","center"),
                        ("words","scramble"),("span","rest"),("digits","native")]:
                v = measure.hits[a+"_"+j][mask].astype(int)-measure.hits[b+"_"+j][mask]
                lo,hi = np.percentile(ratios@np.bincount(ix,weights=v),[2.5,97.5])
                group["comparisons"][a+"_"+b+"_"+j] = dict(gain=int((v>0).sum()),loss=int((v<0).sum()),
                        points=float(100*v.mean()),low=float(lo),high=float(hi))
    return out


def write(name,lines):
    path = ROOT.parent/"tables"/("bridge_"+name+".tex")
    path.write_text("".join(" & ".join(map(str,row))+r" \\"+"\n" for row in lines))


def render(data):
    alignment,alpha,tests,paired = [],[],[],[]
    for k,r in data.items():
        end = NAMES[k]
        for block in r["geometry"]:
            a = block["alphabet"]
            d = block["digits"]
            basic = [end,block["layer"],block["group"]]
            alignment.append([*basic, f'{block["direct"]:.3f}',f'{block["scale"]:.2f}',
                             f'{block["projected"]:.3f}',
                             *[z for name in ("raw","words","scramble","digits")
                               for z in (f'{d[name]["mean"]:.3f}',d[name]["hit"],d[name]["rank"])]])
            alpha.append([*basic,*[v for tag in ("direct","words","scramble")
                                    for v in (f'{a[tag]["cosine"]:.3f}',a[tag]["hit"])]])
        if "results" not in r:
            continue
        for name,g in r["results"].items():
            if name=="clean" and g["n"]==r["results"]["all"]["n"]:
                assert g==r["results"]["all"]
                continue
            for t in SETS:
                tests.append([end,name.title(),g["n"],LABELS[t],
                   *[g[v][t+"_"+j] for j in ROUTES for v in ["first","exact"]]])
            if name=="all":
                for a,b in [("raw","native"),("center","wrong"),("center","switch"),
                            ("words","center"),("words","scramble"),("span","rest")]:
                    def fmt(h):
                        p = g["comparisons"][a+"_"+b+"_"+h]
                        return [p["gain"],p["loss"],*["0.0" if abs(p[v])<.05 else f'{p[v]:.1f}'
                                                     for v in ("points","low","high")]]
                    paired.append([end,LABELS[a],LABELS[b],*fmt("full"),*fmt("both")])
    write("alignment",alignment)
    write("alpha",alpha)
    if tests:
        write("tests",tests)
        write("paired",paired)


def main(partial=False):
    assert all(path_for_source(k).is_file() for k in KEYS)
    data = {}
    for k in KEYS:
        bank,details = geometry(k)
        data[k] = dict(geometry=details)
        print("recipient",k)
        for t in details:
            print(t["layer"],t["group"],[(a,round(v["mean"],2),v["rank"]) for a,v in t["digits"].items()])
        if not partial or (DATA/("bridge_"+k+".json.gz")).is_file():
            data[k]["results"] = assess(k,bank)
            for tag,d in data[k]["results"].items():
                print(tag,d["n"],d["exact"]["actual"],d["exact"]["actual_both"],
                      {m:[d["exact"][m+"_"+j] for j in ROUTES] for m in SETS})
    render(data)
    (ROOT/"bridge.json").write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

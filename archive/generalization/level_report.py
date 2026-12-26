"""Check the groupwise decomposition and compare its components within recipient."""
import json
import sys
import numpy as np
from level_plan import (DATA, GAIN, KEYS, MASKS, NAMES, ROOT, digest, label, load, plans, rows,
                        scale, shifted, source, tags, values)
from bridge_plan import load as other, SETS
from bridge_report import rounding
from scoring import Scores, load as original


def examine(key):
    old,obs = other(key),load(key)
    assert old["rows"]==obs["rows"]==rows() and old["key"]==obs["key"]==key
    assert old["meta"]==obs["meta"]==source(key)[2]["meta"]
    assert old["source"]==obs["source"]=={k:digest(k) for k in KEYS}
    assert obs["plans"]==json.loads(json.dumps({n:[vars(t) for t in a] for n,a in plans().items()}))
    assert np.array_equal(rounding(values(key)),obs["values"])
    links = {"local":"native","MLD":"raw","D":"center"}
    for k,other_k in links.items():
        assert old["values"][SETS.index(other_k)][0]==obs["values"][tags().index(k)]
    names = ["reference","target","clean",*plans()]
    parts = obs["results"]
    for j,t in enumerate(parts):
        assert list(t)==names and len(t["target"]["ids"])==len(rows()[j*obs["bs"]:(j+1)*obs["bs"]])
    def join(field):
        return {k:np.concatenate([v[k][field] for v in parts]) for k in names}
    ids,z = join("ids"),join("logits")
    lut = np.array(obs["meta"]["digits"])
    for k in names:
        assert ids[k].shape==(200,4) and z[k].shape==(200,10) and np.isfinite(z[k]).all()
        valid = np.isin(ids[k][:,0],lut)
        assert np.array_equal(ids[k][valid,0],lut[z[k][valid].argmax(1)])
    for v in ids,z:
        for a,b in [("identity","reference"),("sham","reference"),("local","x100"),("actual","replay")]:
            assert np.array_equal(v[a],v[b])
    for k in ("clean","later"):
        assert np.array_equal(ids["reference"][:,0],ids[k][:,0]) and np.array_equal(z["reference"],z[k])
    stat = Scores(dict(pairs=rows(),ids=ids,digit_logits=z,meta=obs["meta"],heads=original(key+"_test")["heads"]))
    out = dict(layout={})
    for k,a in links.items():
        prev = np.concatenate([v[a+"_full"]["ids"] for v in old["results"]])
        out["layout"][k] = int(np.sum((prev==stat.goal).all(1)!=stat.hits[k]))
    for trial,mask in [("all",np.ones(len(rows()),bool)),("clean",stat.ok)]:
        g = out[trial] = dict(n=int(mask.sum()),scores={},paired={})
        for k in names:
            g["scores"][k] = dict(first=int(stat.first[k][mask].sum()),exact=int(stat.hits[k][mask].sum()),
                                  margin=float(stat.values[k][mask].mean()))
        ns,ix = np.unique(stat.n[mask],return_inverse=True)
        size = np.bincount(ix)
        boot = np.random.default_rng(104677).multinomial(len(ns),np.repeat(1/len(ns),len(ns)),10000)
        def compare(a,b):
            x = stat.hits[a][mask].astype(int)-stat.hits[b][mask]
            t = 100*(boot@np.bincount(ix,weights=x))/(boot@size)
            g["paired"][a+"_"+b] = dict(gain=int((x>0).sum()),loss=int((x<0).sum()),net=float(100*x.mean()),
                                        lo=float(np.percentile(t,2.5)),hi=float(np.percentile(t,97.5)))
        for a,b,c in MASKS:
            if b==0:
                compare(label((a,1,c)),label((a,0,c)))
        for k in ["MLD","MD"]:
            compare(k,shifted(k))
        for k in ["MLD","D","L"]:
            compare(k,"local")
        compare("MLD","L")
        for t in GAIN:
            compare(scale(t),"local")
            compare(scale(t),shifted(scale(t)))
    print(key,out["layout"],out["clean"]["n"],{k:v["exact"] for k,v in out["all"]["scores"].items()})
    return out


def render(data):
    cross,sweep,diff = [],[],[]
    for key,trial in data.items():
        n = NAMES[key]
        def row(k):
            a = trial["all"]["scores"][k]
            b = trial["clean"]["scores"][k]
            return [a["first"],a["exact"],f'{a["margin"]:.2f}',b["exact"]]
        for a,b,c in MASKS:
            if b:
                continue
            i,j = label((a,0,c)),label((a,1,c))
            m,d = ["Other" if v else "Local" for v in (a,c)]
            cross.append([n,m,d,*row(i),*row(j)])
            p = trial["all"]["paired"][j+"_"+i]
            diff.append([n,m,d,p["gain"],p["loss"],*[f"{p[x]:.1f}" for x in ("net","lo","hi")]])
        cross.append([n,"Other","Offset",*row(shifted("MD")),*row(shifted("MLD"))])
        for t in GAIN:
            sweep.append([n,f"{t:g}",*row(scale(t)),*row(shifted(scale(t)))])
    for name,items in [("gain",cross),("sweep",sweep),("diff",diff)]:
        dest = ROOT.parent/"tables"/("level_"+name+".tex")
        dest.write_text("".join(" & ".join(map(str,row))+r" \\"+"\n" for row in items))


def main(partial=False):
    out = {k:examine(k) for k in KEYS if not partial or (DATA/("level_"+k+".json.gz")).is_file()}
    assert out
    render(out)
    (ROOT/"level.json").write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

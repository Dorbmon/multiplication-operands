"""Trace a multiplier change through M32 with and without a new first digit."""
import json
import sys
import numpy as np

from overlap_plan import (DATA,ROOT,SITES,SOURCES,STUDIES,cases,names,variants)
from plan import table,load

LABEL = {"different":"Change","shared":"Same","donors":"Matched"}


def paired(n,ok,hits,cmp):
    u,ix = np.unique(n[ok],return_inverse=True)
    sizes = np.bincount(ix)
    draw = np.random.default_rng(68305).multinomial(len(u),np.ones(len(u))/len(u),10000)
    weights = draw/(draw@sizes)[:,None]
    result = []
    for a,b in cmp:
        gap = hits[a][ok].astype(int)-hits[b][ok]
        lo,hi = np.percentile(100*(weights@np.bincount(ix,weights=gap)),[2.5,97.5])
        result.append(dict(a=a,b=b,gain=int((gap>0).sum()),loss=int((gap<0).sum()),
                           points=float(100*gap.mean()),low=float(lo),high=float(hi)))
    return result


def evaluate(study):
    obj = table("overlap_"+study)
    prev = load("q4_individual")
    assert obj["meta"]==prev["meta"] and obj["study"]==study
    assert {int(k):v for k,v in prev["plan"]["both"].items()}==SITES
    assert obj["spec"]==variants(study) and obj["names"]==names(study)
    rows = cases(study)
    assert obj["cases"]==rows
    n,b,d = np.array([x["row"] for x in rows]).T
    meta = obj["meta"]
    def targets(y):
        return np.asarray([[meta["digits"][int(t)] for t in str(v)]+meta["nl"] for v in y])
    base,goal = targets(n*b),targets(n*d)
    assert np.all((base[:,0]==goal[:,0])==(study!="different"))
    if study!="different":
        assert (base[:,1:3]!=goal[:,1:3]).all()
    seq,z,w = [np.concatenate([r[key] for r in obj["parts"]],1) for key in ("ids","scores","weight")]
    lut = np.array(meta["digits"]+meta["nl"])
    assert seq.shape==w.shape==(len(names(study)),len(rows),4)
    assert z.shape==seq.shape+(11,) and np.isfinite(z).all() and np.all((w>=0)&(w<=1))
    inside = np.isin(seq,lut)
    assert np.array_equal(lut[z.argmax(-1)][inside],seq[inside])
    obs = {}
    for key,t in zip(("ids","scores","weight"),(seq,z,w)):
        q = obs[key] = dict(zip(names(study),t))
        k = 1 if study=="different" else 2
        assert np.array_equal(q["native"][:,:k],q["plain"][:,:k])
        if study!="donors":
            assert np.array_equal(q["sham"],q["plain"]) and np.array_equal(q["read"],q["edited"])
            if key!="weight":
                for a,c in [("hold_e","hold_135"),("hold_later","read"),
                            ("only_e","only_135"),("only_later","hold_all")]:
                    assert np.array_equal(q[a][:,0],q[c][:,0])
    ids = obs["ids"]
    native = (ids["native"]==base).all(1)
    ok = native&(ids["target"]==goal).all(1)
    strict = ok.copy()
    clean = {}
    if study=="donors":
        for code in SOURCES[:-1]:
            m,e = np.array([r["donors"][code] for r in rows]).T
            value = targets(m*e)
            passed = (ids[code]==value).all(1)
            assert np.all((m!=n)&(e!=b))
            assert np.all(value[:,0]==base[:,0]) and (value[:,1:3]!=base[:,1:3]).all()
            assert np.all((e==d)==(code=="4"))
            assert np.all((value[:,1]==goal[:,1])==bool(int(code)&2))
            assert np.all((value[:,2]==goal[:,2])==bool(int(code)&1))
            strict &= passed
            clean[code] = int(passed.sum())
    comparisons = [("edited","hold_135"),("edited","hold_e"),("edited","hold_later"),
                   ("only_135","hold_all"),("only_e","only_later"),("insert_135","insert_all")]
    if study=="donors":
        comparisons = [(f"{k}_{i}",f"{k}_{j}") for k in ("give","replace","whole")
                       for i,j in [("3","4"),("3","0"),("2","1"),("target","3")]]
    final = dict(n=len(rows),baseline=int(native.sum()),target=int((ids["target"]==goal).all(1).sum()),
                 donors=clean,panels={})
    full = {k:(v==goal).all(1) for k,v in ids.items()}
    second = {k:(v[:,:2]==goal[:,:2]).all(1) for k,v in ids.items()}
    conditions = ["plain","edited",*variants(study)]
    for tag,mask in [("raw",np.ones(len(rows),bool)),("clean",ok),("strict",strict)]:
        out = final["panels"][tag] = dict(n=int(mask.sum()),inputs=len(set(n[mask])),arms={})
        for k in conditions:
            z = ids[k][mask]
            out["arms"][k] = dict(first=int((z[:,0]==goal[mask,0]).sum()),two=int(second[k][mask].sum()),
                original_two=None if study=="different" else int((z[:,:2]==base[mask,:2]).all(1).sum()),
                three=int((z[:,:3]==goal[mask,:3]).all(1).sum()),exact=int(full[k][mask].sum()),
                kept=int((full[k]&mask&full["edited"]).sum()),used=(obs["weight"][k][mask]>0).sum(0).tolist())
        for t,hits in (("paired",full),("paired_two",second)):
            out[t] = paired(n,mask,hits,comparisons)
    if study=="different":
        assert prev["cases"]==[r["row"] for r in rows]
        result = final["comparison"] = {}
        for k in variants(study):
            free = np.concatenate([part["ids"]["both_"+k] for part in prev["parts"]])
            target = (free==goal).all(1)
            result[k] = dict(first=int((free[:,0]!=ids[k][:,0]).sum()),free=int(target.sum()),
                             changed=int((full[k]!=target).sum()))
    print(study,int(ok.sum()),int(strict.sum()),{k:int(full[k].sum()) for k in conditions})
    return final


def render(summary):
    rows,contrasts = [],[]
    def short(s):
        return s.replace("_"," ").title()
    for study,result in summary.items():
        p = result["panels"]
        strong = p["strict"]
        for k,arm in strong["arms"].items():
            row = [LABEL[study],short(k),result["n"],strong["n"],p["raw"]["arms"][k]["exact"],
                   *[arm[t] if arm[t] is not None else "--"
                     for t in ("first","two","original_two","three","exact","kept")]]
            if study=="different" and k in result["comparison"]:
                row.extend(result["comparison"][k][q] for q in ("free","changed"))
            else:
                row += ["--","--"]
            rows.append(row)
        for q,r in zip(strong["paired_two"],strong["paired"],strict=True):
            assert q["a"]==r["a"] and q["b"]==r["b"]
            contrasts.append([LABEL[study],short(q["a"]),short(q["b"]),*[v for g in [q,r] for v in
                [g["gain"],g["loss"],*[f'{g[x]:.1f}' for x in ("points","low","high")]]]])
    for tag,data in [("end",rows),("paired",contrasts)]:
        path = ROOT.parent/"tables"/("overlap_"+tag+".tex")
        path.write_text("".join(" & ".join(map(str,row))+r" \\"+"\n" for row in data))


def main(partial=False):
    result = {k:evaluate(k) for k in STUDIES if not partial or (DATA/("overlap_"+k+".json.gz")).exists()}
    assert result
    render(result)
    (ROOT/"overlap.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

"""Token-level integrity checks and free scoring of the two checkpoints' word edits."""
import json
import sys
import numpy as np
from cross_words_plan import (ARMS, BLOCKS, CONTROLS, DATA, KEYS, LINK, NAMES, ROOT, SETS, TYPES,
                              bank, load, rows, signatures, source, spellings)
from bridge_plan import load as prior, SETS as definitions
from bridge_report import rounding

LABEL = dict(base="Original",target="Target",sham="Identity",local19="Local, 19",raw19="Raw, 19",
             adjusted19="Matched, 19",local="Local",raw="Raw",adjusted="Matched",
             unpaired="Unpaired",selfword="Local words",offset="Offset words")
SCRIPT = dict(ascii="Digits",full="Full-width",han="Chinese",formal="Formal",word="English",letter="Letters")


def evaluate(key):
    obs = load(key)
    old = prior(key)
    assert obs["key"]==key and obs["rows"]==rows()==old["rows"]
    assert obs["arms"]==ARMS and obs["controls"]==CONTROLS and obs["blocks"]==BLOCKS
    assert obs["meta"]==source(key)[2]["meta"]==old["meta"] and obs["digests"]==signatures()
    tables,sc = bank(key)
    assert np.array_equal(obs["bank"],rounding(tables)) and np.max(abs(np.array(obs["scale"])-sc))<1.e-10
    for k,t in LINK.items():
        assert obs["bank"][ARMS.index(k)]==old["values"][definitions.index(t.split("_")[0])]
    tokens = [spellings(k)[1] for k in KEYS]
    assert tokens[0]==tokens[1]
    x,z = np.array(obs["ids"]),np.array(obs["scores"])
    assert x.shape==(len(ARMS)+len(CONTROLS),len(rows()),4) and z.shape==x.shape+(11,) and np.isfinite(z).all()
    assert np.array_equal(x[0],x[2]) and np.array_equal(z[0],z[2])
    lut = np.array(obs["meta"]["digits"]+obs["meta"]["nl"])
    valid = np.isin(x,lut)
    assert np.array_equal(x[valid],lut[z.argmax(-1)][valid])
    n,b,d = np.array(rows()).T
    def target(v):
        return lut[np.stack([v//100,(v//10)%10,v%10,np.full(len(v),10)],1)]
    a,t = target(n*b),target(n*d)
    assert (a[:,0]!=t[:,0]).all()
    def exact(r,y):
        return (r==y).all(-1)
    ok = exact(x[0],a)&exact(x[1],t)
    names = CONTROLS+ARMS
    y = dict(zip(names,x,strict=True))
    hits = {k:exact(q,t) for k,q in y.items()}
    result = dict(matched={},adjustments=sc.tolist(),panels={})
    # Exploratory re-scoring of the negative control. The shifted digit may
    # give the original multiplier, or require an answer shorter than three digits.
    shifted = d%9+1
    assert np.array_equal(obs["bank"][ARMS.index("offset")],
                          np.roll(obs["bank"][ARMS.index("scaled_word")],-1,axis=1))
    def shifted_hit(ids, num):
        expected = [int(lut[int(s)]) for s in str(num)] + [int(lut[10])]
        return list(ids[:len(expected)]) == expected
    alt = np.array([shifted_hit(u,h) for u,h in zip(y["offset"],n*shifted,strict=True)])
    assert not np.any(alt & hits["offset"])
    result["targets"] = {str(j):int(np.sum(d==j)) for j in range(1,10)}
    result["shift"] = {}
    for group,mask in (("All",d>0),("Same",b==shifted),("Changed",b!=shifted),
                       ("Two digits",d==9),("Three changed",(d!=9)&(b!=shifted))):
        result["shift"][group] = dict(n=int(mask.sum()), left=len(np.unique(n[mask])),
            facts=len(set(zip(n[mask],shifted[mask]))), correct=int(alt[mask].sum()),
            intended=int(hits["offset"][mask].sum()), direct=int(hits["direct_word"][mask].sum()),
            scaled=int(hits["scaled_word"][mask].sum()))
    for k,v in LINK.items():
        baseline = exact(np.concatenate([q[v]["ids"] for q in old["results"]]),t)
        result["matched"][k] = dict(different=int(np.sum(hits[k]!=baseline)),
            free_only=int(np.sum(hits[k]&~baseline)),prior_only=int(np.sum(baseline&~hits[k])))
    for trial,mask in [("all",np.ones(len(rows()),bool)),("clean",ok)]:
        ns,ix = np.unique(n[mask],return_inverse=True)
        size = np.bincount(ix)
        w = np.random.default_rng(23019).multinomial(len(ns),np.ones(len(ns))/len(ns),10000)
        r = result["panels"][trial] = dict(n=int(mask.sum()),left=len(ns),counts={},comparisons={})
        for k,v in y.items():
            r["counts"][k] = dict(first=int((v[mask,0]==t[mask,0]).sum()),exact=int(hits[k][mask].sum()),
                                  kept=int(exact(v,a)[mask].sum()))
        for p,q in [("scaled_word","offset"),("scaled_word","direct_word"),("scaled_word","scaled_letter"),
                    ("scaled_word","selfword"),("unpaired","raw"),("unpaired","adjusted")]:
            delta = hits[p][mask].astype(int)-hits[q][mask]
            boot = 100*(w@np.bincount(ix,weights=delta))/(w@size)
            r["comparisons"][p+"-"+q] = dict(gain=int((delta>0).sum()),loss=int((delta<0).sum()),
                                  points=float(100*delta.mean()),low=float(np.percentile(boot,2.5)),
                                  high=float(np.percentile(boot,97.5)))
        print(key,trial,r["n"],{k:v["exact"] for k,v in r["counts"].items()})
    print("matched",key,result["matched"])
    return result


def write(name,items):
    p = ROOT.parent/"tables"/("words_"+name+".tex")
    p.write_text("".join(" & ".join(map(str,r))+r" \\"+"\n" for r in items))


def render(results):
    source_rows,comparisons,controls = [],[],[]
    offsets=[]
    for k,result in results.items():
        for title,panel in result["shift"].items():
            offsets.append([NAMES[k],title,*[panel[x] for x in
                            ("n","left","facts","direct","scaled","intended","correct")]])
        a = result["panels"]
        def cells(t):
            y = a["all"]["counts"][t]
            return [y["first"],y["exact"],y["kept"],a["clean"]["counts"][t]["exact"]]
        def show(q):
            if q in LABEL:
                return LABEL[q]
            j,r = q.split("_")
            return SCRIPT[r]+(" adjusted" if j=="scaled" else " raw")
        for t in SETS:
            source_rows.append([NAMES[k],SCRIPT[t],a["clean"]["n"],*[u for j in TYPES for u in cells(j+"_"+t)]])
        for t,name in LABEL.items():
            prev = result["matched"].get(t)
            controls.append([NAMES[k],name,*cells(t),*[prev[q] if prev else "--" for q in
                                               ("free_only","prior_only")]])
        for key,v in a["all"]["comparisons"].items():
            p,q = key.split("-")
            comparisons.append([NAMES[k],show(p),show(q),v["gain"],v["loss"],
                                *[f"{v[t]:.1f}" for t in ("points","low","high")]])
    write("scripts",source_rows)
    write("controls",controls)
    write("paired",comparisons)
    write("shift",offsets)


def main(partial=False):
    results = {k:evaluate(k) for k in KEYS if not partial or (DATA/("cross_words_"+k+".json.gz")).exists()}
    assert results
    render(results)
    (ROOT/"cross_words.json").write_text(json.dumps(results,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

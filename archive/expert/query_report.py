"""Keep the four target strings fixed while changing the query receiving a write."""
import json
import sys

import numpy as np

from columns_plan import DATA, ORDER, PROMPTS, ROOT, label, rows
from columns_report import summarize
from plan import table
from query_plan import CONTRASTS, MODES, NAMES, READS, specification


def analyze(tag):
    obj = table("query_q25_"+tag)
    prev = table("columns_q25_"+tag)
    assert obj["tag"]==tag and obj["inputs"]==prev["rows"]==rows()
    assert obj["spec"]==json.loads(json.dumps(specification())) and obj["names"]==NAMES
    assert obj["meta"]==prev["meta"] and obj["meta"]["prefix"]==PROMPTS[tag]
    vocab = np.array(obj["meta"]["digits"]+obj["meta"]["nl"])
    n,b,d,m,r,e = np.array(obj["inputs"]).T
    p,q,s,t = ordinary = np.stack([n*b,n*d,m*e,r*e])
    donor = np.stack([s,s,t,t],1)
    read = np.stack([p,q,p,q],1)
    want = 10*(donor//10)+read%10
    def tok(v):
        return vocab[np.stack([v//100,v//10%10,v%10,np.full_like(v,10)],-1)]
    assert [len(part["ids"][0]) for part in obj["parts"]]==[
        min(obj["bs"],len(n)-j) for j in range(0,len(n),obj["bs"])]
    ys,logits = [np.concatenate([a[k] for a in obj["parts"]],1) for k in ("ids","scores")]
    assert ys.shape==(len(NAMES),len(n),4) and logits.shape==ys.shape+(11,)
    assert np.isfinite(logits).all() and (ys>=0).all()
    inside = np.isin(ys,vocab)
    assert np.array_equal(ys[inside],vocab[logits.argmax(-1)][inside])
    ids,z = [dict(zip(NAMES,v,strict=True)) for v in (ys,logits)]
    for value in (ids,z):
        for col,ref in zip("bd",("n","edited")):
            assert np.array_equal(value["sham_"+col],value[ref])
        for mode in MODES:
            site,_,when = mode.partition("-")
            for u,v in ORDER:
                src = value[label(mode,u,v)]
                if mode!="E":
                    ref = "n" if v=="b" or when in ("T","H7","H8") else "edited"
                    assert np.array_equal(src[:,0],value[ref][:,0])
                if site=="copy":
                    assert np.array_equal(src[:,1],value[u][:,1])
                if when in READS:
                    unchanged = value[label(site,u,"b")]
                    if v=="b":
                        assert np.array_equal(src,unchanged)
                    elif when!="omit":
                        assert np.array_equal(src[:,:2],unchanged[:,:2])
                    else:
                        assert np.array_equal(src[:,:2],value[label(site,u,"d")][:,:2])
    ok = (ys[:4]==tok(ordinary)).all((0,2))
    good = ok & (ids["edited"]==tok(q)).all(1)
    out = {t:np.stack([ids[label(t,u,v)] for u,v in ORDER],1) for t in MODES}
    result = summarize("q25",tag,n,p,q,e,donor,read,want,tok,ok,good,ordinary,ys,ids,out,None,CONTRASTS)
    before = dict(zip(prev["names"],np.concatenate([a["ids"] for a in prev["parts"]],1)))
    same = {v:v for v in NAMES[:7]}
    same.update({label("E",u,v):label("full",u,v) for u,v in ORDER})
    result["changes"] = {k:int(np.any(ids[k]!=before[v],axis=1).sum()) for k,v in same.items()}
    # A full d-versus-b comparison has a common unchanged b branch.
    # Tabulate the d branch alone for all T comparisons.
    for panel,mask in (("Raw",np.ones(len(n),dtype=bool)),("Clean",ok),("Read",good)):
        cells = result["panels"][panel]["scores"]
        for k,v in out.items():
            hits = (v==tok(want)).all(2)[mask].reshape(-1,2)
            cells[k].update(old=int(hits[:,0].sum()),new=int(hits[:,1].sum()))
            assert cells[k]["old"]+cells[k]["new"]==cells[k]["split"]
    return result


def render(summary):
    rows1,rows2,comp,checks = [],[],[],[]
    for tag,panel in summary.items():
        prefix = "O" if tag=="original" else "F"
        raw = panel["panels"]["Raw"]
        checks.append([prefix,*panel["ordinary"],panel["read"],sum(panel["clean"]),sum(panel["edited"]),
                       sum(v for k,v in panel["changes"].items() if k.startswith("E_"))])
        for mode in MODES:
            scores = raw["scores"][mode]
            rows1.append([prefix,mode,*[scores[k] for k in
                      ("prefix","old","new","split","both_read","both_donor","four","donor","read","flipped","reversed")]])
            rows2.append([prefix,mode,*[p for test in ("Clean","Read") for v in [panel["panels"][test]] for p in
                [v["n"],*[v["scores"][mode][q] for q in ("old","new","split","four")]]]])
        for row in raw["comparisons"]:
            comp.append([prefix,row["a"],row["b"],*[x for v in (row["every"],row["four"]) for x in
                            [v["gains"],v["losses"],*[f"{v[j]:.1f}" for j in ("points","lo","hi")]]]])
    for k,z in dict(raw=rows1,eligible=rows2,paired=comp,checks=checks).items():
        (ROOT.parent/"tables"/("tens_"+k+".tex")).write_text(
            "".join(" & ".join(map(str,line))+r" \\"+"\n" for line in z))


def main(partial=False):
    result = {tag:analyze(tag) for tag in PROMPTS if not partial or (DATA/("query_q25_"+tag+".json.gz")).exists()}
    render(result)
    (ROOT/"query.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

"""Four routes for the original multiplier in Qwen3.5-0.8B."""
import gzip
import json
import sys
from itertools import combinations

import numpy as np

from recur_plan import (BITS, DATA, DIRECT, PANELS, ROOT, branches, label, names, rows)
from identity_plan import outputs, values
from identity_report import outcomes
from across_report import columns


def metrics(n,outcomes):
    """Effects of changing a to h, preserving requests within a left operand."""
    contrasts = {}
    parts = {k:1<<i for i,k in enumerate(BITS)}
    parts["CH"] = 3
    for k,bit in parts.items():
        for t in range(16):
            if t&bit:
                continue
            contrasts[k+"_"+label(t)] = outcomes[t+bit]-outcomes[t]
    for i,j in combinations(parts,2):
        u,v = parts[i],parts[j]
        if u&v or i=="O" or j=="O":
            continue
        for t in range(16):
            if not t&(u|v):
                contrasts[i+"-"+j+"_"+label(t)] = (outcomes[t+u+v]-outcomes[t+v])-(outcomes[t+u]-outcomes[t])
    contrasts["joint"] = outcomes[-1]-outcomes[0]
    totals = np.stack(list(contrasts.values()))
    unique,ix = np.unique(n,return_inverse=True)
    size = np.bincount(ix)
    draw = np.random.default_rng(46635).multinomial(len(size),np.ones(len(size))/len(size),10000)
    by_n = np.stack([np.bincount(ix,weights=x) for x in totals],1)
    intervals = np.percentile(100*(draw@by_n)/(draw@size)[:,None],[2.5,97.5],axis=0)
    return {k:dict(positive=int(np.sum(x>0)),negative=int(np.sum(x<0)),net=int(x.sum()),
                   points=100*float(x.mean()),low=float(lo),high=float(hi))
            for k,x,(lo,hi) in zip(contrasts,totals,intervals.T,strict=True)}


def evaluate(panel):
    obj = json.loads(gzip.decompress((DATA/f"recur_{panel}.json.gz").read_bytes()))
    earlier = values(panel,"q35s")
    assert obj["cases"]==earlier["cases"]==rows(panel) and obj["meta"]==earlier["meta"]
    assert obj["masks"]==branches() and obj["names"]==names() and obj["bits"]==BITS and obj["mode"]==panel
    assert earlier["chosen"]==15
    y = outputs(obj)
    b = outputs(earlier)
    mapping = {"empty":"first","K":"only15","CHO":"omit15","CHKO":"second",
               "base":"base","alt":"alt","goal":"goal"}
    diffs = {k:int(np.sum(y[k]!=b[v])) for k,v in mapping.items()}
    x = np.concatenate([z["ids"] for z in obj["data"]],1)
    z = np.concatenate([t["scores"] for t in obj["data"]],2).transpose(1,2,0,3)
    assert x.shape==(len(names()),len(obj["cases"]),5) and z.shape==x.shape+(11,) and np.isfinite(z).all()
    lut = np.array(obj["meta"]["digits"]+obj["meta"]["nl"])
    good = np.isin(x,lut)
    assert np.array_equal(x[good],lut[z.argmax(-1)][good])
    for a in (x,z):
        assert np.array_equal(a[:2],a[3:5])
        for j in DIRECT:
            assert np.array_equal(a[names().index(label(j))],a[names().index("direct_"+label(j))])
    for key,a in zip(names(),x,strict=True):
        assert np.array_equal(columns(a,a,lut)[0],y[key])
    n,a,h,d = np.array(obj["cases"]).T
    masks = {"all":np.ones_like(n,bool),"clean":(y["base"]==n*a)&(y["alt"]==n*h)&(y["goal"]==n*d)}
    if panel=="test":
        masks["same"] = d>3
    out = dict(differences=diffs,panels={})
    answers = np.stack([y[label(k)] for k in range(16)])
    codes = {k:(answers==t).astype(int) for k,t in zip(["nd","na","nh"],[n*d,n*a,n*h])}
    for k,mask in masks.items():
        r = out["panels"][k] = dict(n=int(mask.sum()),inputs=int(len(np.unique(n[mask]))))
        r["counts"] = [outcomes(v,n*a,n*h,n*d,mask) for v in answers]
        r["effects"] = {t:metrics(n[mask],q[:,mask]) for t,q in codes.items()}
    print(panel,diffs)
    print({label(i):s["requested"] for i,s in enumerate(out["panels"]["all"]["counts"])})
    return out,codes


def render(out):
    counts,effects,interactions = [],[],[]
    for trial,entry in out["individual"].items():
        tag = "1,2" if trial=="test" else "2,3"
        for k,sub in entry["panels"].items():
            for i,rec in enumerate(sub["counts"]):
                counts.append([tag,k.title(),sub["n"],label(i),*[rec[t] for t in ("requested","first","second","other")]])
            if k=="clean":
                continue
            for t,record in sub["effects"]["nd"].items():
                if t=="joint":
                    continue
                part,rest = t.split("_")
                if "-" in part:
                    if k!="all":
                        continue
                    ks = part.split("-")
                    interactions.append([tag,*ks,rest,*[f'{record[j]:.1f}' for j in ("points","low","high")]])
                else:
                    if k!="all" and rest not in ("empty","O","CHKO".replace(part,"")):
                        continue
                    effects.append([tag,k.title(),part,rest,record["positive"],record["negative"],
                                    *[f'{record[j]:.1f}' for j in ("points","low","high")]])
    for tag,table in [("counts",counts),("effects",effects),("interactions",interactions)]:
        if tag=="interactions":
            chunks = [table]
        else:
            chunks = [[r for r in table if r[0]==t] for t in ("1,2","2,3")]
        for i,chunk in enumerate(chunks):
            path = ROOT.parent/"tables"/("recur_"+tag+("" if len(chunks)==1 else str(i))+".tex")
            path.write_text("".join(" & ".join(map(str,line))+r" \\"+"\n" for line in chunk))


def main(partial=False):
    result = dict(individual={})
    codes = {}
    for panel in PANELS:
        if partial and not (DATA/f"recur_{panel}.json.gz").is_file():
            continue
        result["individual"][panel],codes[panel] = evaluate(panel)
    assert result["individual"]
    if len(codes)==2:
        n,a,h,d = np.array(rows("control")).T
        m = np.array(rows("test"))[:,3]>3
        assert np.array_equal(np.array(rows("test"))[m][:,[0,3]],np.stack([n,d],1))
        result["same"] = metrics(n,codes["test"]["nd"][:,m]-codes["control"]["nd"])
    render(result)
    (ROOT/"recurrent.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

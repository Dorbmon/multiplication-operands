"""Reconstruct every choice of sources in block 16 and summarize the factorial design."""
import gzip
import json
import math
from itertools import combinations,permutations
import sys

import numpy as np

from factor_plan import ANCHORS,ALL,BITS,DATA,PANELS,ROOT,TOTAL,label,names,rows
from across_report import columns
from identity_report import outcomes


def contrasts():
    eye=np.eye(TOTAL,dtype=int)
    vectors={}
    for j,bit in enumerate(BITS):
        a=1<<j
        vectors[bit+"_only"]=eye[a]-eye[0]
        vectors[bit+"_omit"]=eye[ALL]-eye[ALL-a]
        vals=np.zeros(TOTAL)
        for old in range(TOTAL):
            if old&a:continue
            small=old.bit_count()
            mult=1/(5*math.comb(4,small))
            vals+=mult*(eye[old+a]-eye[old])
        vectors[bit+"_mean"]=vals
    # Compare to the explicit 120 orders, independently of the formula.
    orders={t:np.zeros(TOTAL) for t in BITS}
    for path in permutations(range(5)):
        before=0
        for j in path:
            after=before+(1<<j)
            orders[BITS[j]]+=eye[after]-eye[before]
            before=after
    for t in BITS:
        np.testing.assert_allclose(vectors[t+"_mean"],orders[t]/120,rtol=0,atol=1.e-15)
    vectors["total"]=eye[ALL]-eye[0]
    vectors["early"]=eye[14]-eye[0]
    vectors["early_last"]=eye[ALL]-eye[17]
    for j,k in combinations(range(5),2):
        a,b=1<<j,1<<k
        vals=[eye[m+a+b]-eye[m+a]-eye[m+b]+eye[m] for m in range(TOTAL) if not m&(a+b)]
        assert len(vals)==8
        vectors[BITS[j]+BITS[k]]=np.mean(vals,axis=0)
    assert all(abs(v.sum())<1.e-12 for v in vectors.values())
    return vectors


def effects(n,z):
    factors=contrasts()
    y=np.stack(list(factors.values()))@z.astype(float)
    np.testing.assert_allclose(y[[2,5,8,11,14]].sum(0),z[-1].astype(int)-z[0],rtol=0,atol=1.e-12)
    ids,ix=np.unique(n,return_inverse=True)
    sums=np.stack([np.bincount(ix,weights=values) for values in y],1)
    sample=np.random.default_rng(973505).multinomial(len(ids),np.ones(len(ids))/len(ids),10000)
    boot=sample@sums/((sample@np.bincount(ix))[:,None])
    limits=np.percentile(100*boot,[2.5,97.5],axis=0)
    return {k:dict(net=float(t.sum()),points=float(100*t.mean()),low=float(lo),high=float(hi))
            for k,t,(lo,hi) in zip(factors,y,limits.T,strict=True)}


def unpack(panel):
    obj=json.loads(gzip.decompress((DATA/("factor_"+panel+".json.gz")).read_bytes()))
    previous=json.loads(gzip.decompress((DATA/("key_"+panel+".json.gz")).read_bytes()))
    assert obj["panel"]==panel and obj["bits"]==BITS
    assert obj["names"]==names() and obj["items"]==previous["items"]==rows(panel)
    assert obj["meta"]==previous["meta"] and obj["prefix"]==previous["prefix"]
    bs=obj["bs"]
    data=obj["batches"]
    for i,b in enumerate(data):
        assert np.shape(b["ids"])==(len(names()),min(bs,len(obj["items"])-i*bs),5)
    ids=np.concatenate([b["ids"] for b in data],axis=1)
    logits=np.concatenate([b["scores"] for b in data],axis=1)
    assert ids.shape==(len(names()),len(obj["items"]),5)
    assert logits.shape==ids.shape+(11,) and np.isfinite(logits).all()
    lut=np.array([*range(15,25),198])
    numeric=np.isin(ids,lut)
    assert np.array_equal(ids[numeric],lut[logits.argmax(-1)][numeric])
    for arr in (ids,logits):
        v=dict(zip(names(),arr))
        for key,item in ANCHORS.items():
            assert np.array_equal(v[key],v[label(item)])
    answer=lambda y:columns(y,y,lut)[0]
    scores={k:answer(a) for k,a in zip(names(),ids)}
    old=np.concatenate([b["ids"] for b in previous["batches"]],1)
    audit={k:int(np.sum(scores[k]!=answer(old[previous["names"].index(k)])))
           for k in ["a","h","d",*ANCHORS]}
    n,a,h,d=np.asarray(obj["items"]).T
    terms={"nd":n*d,"na":n*a,"nh":n*h}
    values=np.stack([scores[label(i)] for i in range(TOTAL)])
    filters={"all":np.ones_like(n,dtype=bool),
             "clean":(scores["a"]==n*a)&(scores["h"]==n*h)&(scores["d"]==n*d)}
    if panel=="test":filters["matched"]=d>3
    result=dict(audit=audit,panels={})
    for p,mask in filters.items():
        counts=[outcomes(y,n*a,n*h,n*d,mask) for y in values]
        out=result["panels"][p]=dict(n=int(mask.sum()),inputs=int(len(np.unique(n[mask]))),
            counts=counts,effects={k:effects(n[mask],(values==t)[:,mask]) for k,t in terms.items()})
        assert max(abs(sum(c[q+"_mean"]["points"] for q in BITS)-c["total"]["points"])
                   for c in out["effects"].values())<1.e-9
    return result,{k:values==t for k,t in terms.items()}


def fmt(d):
    return [f"{d[s]:.1f}" if abs(d[s])>=.05 else "0.0" for s in ("points","low","high")]


def render(result):
    ordered=list(result["individual"].items())
    rows,marginal,interactions=[],[],[]
    for j in range(TOTAL):
        x=[j,label(j)]
        for _,data in ordered:
            s=data["panels"]["all"]["counts"][j]
            x+=[s[t] for t in ("requested","first","second","other")]
        rows.append(x)
    for panel,data in ordered:
        print(panel,"answer differences",data["audit"])
        tag={"screen":"Dev.","test":"1,2","control":"2,3"}[panel]
        for sample,rec in data["panels"].items():
            title={"all":"All","clean":"Clean","matched":"Same"}[sample]
            fields=rec["effects"]["nd"]
            if sample=="all":
                print(panel, {k:round(v["points"],1) for k,v in fields.items() if k.endswith("_mean")or len(k)==2 or k in ("total","early")})
            for t in BITS:
                marginal.append([tag,title,rec["n"],t,*[v for k in ("_only","_omit","_mean")for v in fmt(fields[t+k])]])
    for j,k in combinations(BITS,2):
        t=j+k
        interactions.append([t,*[v for _,a in ordered for v in fmt(a["panels"]["all"]["effects"]["nd"][t])]])
    for label_,data in dict(table=rows,share=marginal,effects=interactions).items():
        p=ROOT.parent/"tables"/("factor_"+label_+".tex")
        p.write_text("".join(" & ".join(map(str,row))+r" \\"+"\n" for row in data))


def main(partial=False):
    results,raw={},{}
    for panel in PANELS:
        if partial and not (DATA/("factor_"+panel+".json.gz")).exists():continue
        results[panel],raw[panel]=unpack(panel)
    assert results
    out=dict(individual=results)
    if "test" in raw and "control" in raw:
        n,a,h,d=np.array(rows("control")).T
        mask=np.array(rows("test"))[:,3]>3
        out["matched"] = effects(n,raw["test"]["nd"][:,mask].astype(float)-raw["control"]["nd"])
    render(out)
    (ROOT/"factor.json").write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

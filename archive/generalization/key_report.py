"""Check the direct and decomposed key replacements, then score free answers."""
import gzip
import json
import sys

import numpy as np
from key_plan import (DATA, DIRECTIONS, HEADS, PANELS, PARTS, ROOT, SETS, arms, rows, variants)
from identity_plan import outputs, values
from identity_report import outcomes
from across_report import columns


def unpack(panel):
    obj = json.loads(gzip.decompress((DATA/("key_"+panel+".json.gz")).read_bytes()))
    meta, data = obj["meta"], obj["batches"]
    reference = values(panel)
    assert obj["items"] == reference["cases"] == rows(panel)
    assert meta["model"] == reference["meta"]["name"] and meta["revision"] == reference["meta"]["revision"]
    assert obj["prefix"] == reference["meta"]["prefix"]
    assert meta["dtype"] == "torch.bfloat16" and obj["panel"] == panel and obj["names"] == arms()
    assert len(set(arms())) == len(arms())
    sizes = [min(obj["bs"],len(obj["items"])-j) for j in range(0,len(obj["items"]),obj["bs"])]
    assert len(sizes)==len(data)
    for m,b in zip(sizes,data):
        assert np.shape(b["ids"]) == (len(arms()),m,5)
    tokens = np.concatenate([b["ids"] for b in data], axis=1)
    logits = np.concatenate([b["scores"] for b in data], axis=1)
    assert np.isfinite(logits).all() and logits.shape == tokens.shape+(11,)
    lut = np.array([*range(15,25),198])
    mask = np.isin(tokens,lut)
    assert np.array_equal(tokens[mask],lut[logits.argmax(-1)[mask]])
    for arr in (tokens,logits):
        by = dict(zip(arms(),arr))
        for t in DIRECTIONS:
            assert np.array_equal(by[t+"_old"],by[t+"_unchanged"])
            assert np.array_equal(by[t+"_old"][:,0],by[t+"_later"][:,0])
            assert np.array_equal(by[t+"_key"][:,0],by[t+"_first"][:,0])
    y = {k: columns(v,v,lut)[0] for k,v in zip(arms(),tokens)}
    prev = outputs(reference)
    cases = np.array(obj["items"])
    n,a,h,d = cases.T
    primary = {"a":"base","h":"alt","d":"goal","a_old":"first","h_old":"second"}
    if panel=="screen" or reference["chosen"]==16:
        primary.update(a_key="only16",h_key="omit16")
    deviations = {k:int(np.count_nonzero(y[k]!=prev[t])) for k,t in primary.items()}
    geometry = {k: np.concatenate([b["geometry"][k] for b in data],axis=1) for k in data[0]["geometry"]}
    for k,v in geometry.items():
        assert v.shape == (2,len(cases),HEADS) and np.isfinite(v).all()
        if k in ("old","new"):
            assert np.all((0<=v)&(v<=1))
        elif k!="log_odds":
            assert v.min()>=0
    g = geometry
    p = g["old"]
    q = g["new"]
    t = np.exp(g["log_odds"])
    assert np.max(np.abs(q*(1-p+t*p)-t*p)/(1+t*p)) < 1.e-5
    for left,right in [("error","scale"),("new_error","new_scale")]:
        assert np.linalg.norm(g[left])/np.linalg.norm(g[right]) < .05
    eps = 2.e-4
    assert np.all(g["combined"]<=g["direct"]+g["others"]+eps)
    assert np.all(g["combined"]>=np.abs(g["direct"]-g["others"])-eps)
    return y,g,deviations,(n,a,h,d)


def compare(n,z,reference,mask):
    diff = np.column_stack([v[mask].astype(float)-reference[mask] for v in z.values()])
    names,inv = np.unique(n[mask],return_inverse=True)
    counts = np.bincount(inv)
    sample = np.random.default_rng(43108).multinomial(len(names),np.ones(len(names))/len(names),10000)
    agg = np.stack([np.bincount(inv,weights=c) for c in diff.T],axis=1)
    boot = (sample@agg)/(sample@counts)[:,None]*100
    out = {}
    for j,k in enumerate(z):
        lo,hi = np.percentile(boot[:,j],[2.5,97.5])
        c = diff[:,j]
        out[k] = dict(gain=int((c>0).sum()),loss=int((c<0).sum()),points=100*float(c.mean()),
                      low=float(lo),high=float(hi))
    return out


def evaluate(panel):
    y,g,deviations,(n,a,h,d) = unpack(panel)
    first,second,goal=n*a,n*h,n*d
    masks = {"all":np.ones_like(n,dtype=bool), "clean": (y["a"]==first)&(y["h"]==second)&(y["d"]==goal)}
    if panel=="test":
        masks["matched"]=d>3
    result = dict(deviations=deviations, panels={}, geometry={}, formula={})
    for tag,mask in masks.items():
        report = result["panels"][tag] = dict(count=int(mask.sum()),unique=len(np.unique(n[mask])),
          scores={k:outcomes(z,first,second,goal,mask) for k,z in y.items()}, paired={})
        for t in DIRECTIONS:
            key = t+"_old"
            vals = {k:y[t+"_"+k] for k in variants()}
            for name,true in (("goal",goal),("one",first)):
                hit = {k:z==true for k,z in vals.items()}
                report["paired"][t+"_"+name] = compare(n,hit,y[key]==true,mask)
            result["formula"][t] = dict(changed=int(np.sum(vals["all_both"]!=vals["key"])))
    if panel in ("test","control"):
        # The target digit d changes the value supplied but is absent from Q,K at E.
        for k in ("old","new","log_odds"):
            assert np.ptp(g[k].reshape(2,152,-1,14),axis=2).max() == 0
    for j,t in enumerate(DIRECTIONS):
        for u,v in (("key","all_both"),("key","all_right"),("key","pair_both"),
                    ("old","all_others"),("old","key")):
            z1,z2 = (y[t+"_"+label] for label in (u,v))
            result["formula"][t][u+"_"+v] = dict(
                answer=int((z1!=z2).sum()), hits=int(((z1==goal)!=(z2==goal)).sum()))
        heads = []
        for h in range(HEADS):
            get=lambda k:g[k][j,:,h]
            rec={k:float(get(k).mean()) for k in g}
            rec["increase"]=int(np.sum(get("new")>get("old")))
            rec["rmse"]=float(np.linalg.norm(get("error"))/np.linalg.norm(get("scale")))
            rec["qrmse"]=float(np.linalg.norm(get("new_error"))/np.linalg.norm(get("new_scale")))
            heads.append(rec)
        result["geometry"][t]=heads
    return result


def table(name,rows):
    file=ROOT.parent/"tables"/("key_"+name+".tex")
    file.write_text("".join(" & ".join(map(str,row))+r" \\"+"\n" for row in rows))


def summary(d):
    return [d[k] for k in ("requested","first","second","other")]


def paired(d):
    return [d["gain"],d["loss"]]+[f"{d[k]:.1f}" for k in ("points","low","high")]


def render(all_results):
    counts,heads,parts,control,aux,geom = [],[],[],[],[],[]
    simple = dict(old="Old",key="New",all_both="Formula",first="First",later="Later",
                  pair_both="Pair",rest_both="Rest",H7_both="H7",H8_both="H8")
    for panel,result in all_results.items():
        name = dict(screen="Dev.",test="1,2",control="2,3")[panel]
        full = result["panels"]["all"]
        scores = full["scores"]
        print(panel,result["deviations"],result["formula"])
        for tag,report in result["panels"].items():
            s=report["scores"]
            rows = dict(all="All",clean="Clean",matched="Same")[tag]
            for k in ("a","h","d","a_Kh","h_Ka","d_Ka","d_Kh"):
                aux.append([name,rows,report["count"],*(k.split("_K") if "_" in k else [k,k]),*summary(s[k])])
            for mode,title in simple.items():
                vals = [v for t in DIRECTIONS for v in summary(s[t+"_"+mode])]
                if tag=="all" or mode in ("old","key","pair_both","rest_both"):
                    counts.append([name,rows,report["count"],title,*vals])
                if mode in ("key","pair_both","rest_both","H7_both","H8_both","first","later") and tag!="clean":
                    control.append([name,rows,title,*[x for t in DIRECTIONS for x in paired(report["paired"][t+"_goal"][mode])]])
        for j in range(HEADS):
            cells = [v for t in DIRECTIONS for v in summary(scores[f"{t}_H{j}_both"])[:3]]
            heads.append([name,j,*cells])
            for t in DIRECTIONS:
                g=result["geometry"][t][j]
                if panel != "test":continue
                geom.append([name,t,j,*[f'{g[k]:.4f}' for k in ("old","new","log_odds")],g["increase"],
                    *[f'{g[k]:.4f}' for k in ("direct","others","left","combined","rmse","qrmse")]])
        for t in DIRECTIONS:
            for group in list(SETS)[:5]:
                cells = [v for k in PARTS for v in summary(scores[t+"_"+group+"_"+k])[:2]]
                parts.append([name,t,group.capitalize() if group.islower() else group,*cells])
                if group in ("all","pair"):
                    print(t,group,cells)
    for title,items in (("counts",counts),("heads",heads),("parts",parts),("paired",control),
                        ("alone",aux),("weights",geom)):
        table(title,items)


def main(partial=False):
    result = {panel:evaluate(panel) for panel in PANELS if not partial or (DATA/("key_"+panel+".json.gz")).exists()}
    assert result
    render(result)
    (ROOT/"key.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

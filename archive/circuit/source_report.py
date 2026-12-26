"""Recompute the 1,024-mask game, check endpoints and score full generations."""
import gzip
import json
from math import comb
import sys

import numpy as np
from source_plan import (HERE,SITES,BIT,FULL,IDENTITY,COMPONENTS,PARTS,
                         PREFIXES,choose,names,plans,rows)
from checkpoints import MODELS
from competition_report import uncertainty

def emit(name,body):
    lines=[" & ".join(map(str,row))+r" \\" for row in body]
    (HERE.parent/"tables"/f"source_{name}.tex").write_text("\n".join(lines)+"\n")


def shapley(score):
    """Average the change when adding a site over uniformly ordered sites."""
    m=len(SITES)
    s=np.arange(FULL+1)
    result={}
    for name,bit in BIT.items():
        start=s[(s&bit)==0]
        weight=np.array([1/(m*comb(m-1,int(j).bit_count()))for j in start])
        assert np.isclose(weight.sum(),1.)
        result[name]=float(((score[start+bit]-score[start])*weight).sum())
    assert np.isclose(sum(result.values()),score[FULL]-score[0],rtol=1e-10,atol=1e-10)
    return result


def load(tag):
    obj=json.loads(gzip.decompress((HERE/"data"/f"sources_{tag}.json.gz").read_bytes()))
    assert obj["tag"]==tag and obj["rows"]==rows(tag) and obj["prefix"]==PREFIXES[tag]
    assert tuple(obj["sites"])==SITES and tuple(obj["ordinary"])==IDENTITY
    meta=obj["meta"]
    assert (meta["model"],meta["revision"])==MODELS["q25"]
    assert meta["dtype"]=="torch.float32" and meta["attention"]=="math" and not meta["tf32"]
    batches=obj["parts"]
    assert [len(a["ordinary"]) for a in batches]==[min(obj["batch"],len(obj["rows"])-i)
              for i in range(0,len(obj["rows"]),obj["batch"])]
    def field(k):return np.concatenate([p[k] for p in batches])
    a,w,g=map(field,["ordinary","winner","gap"])
    n,b,m,d=np.asarray(obj["rows"]).T
    y=np.stack([n*b,m*b,n*d,m*d],1)
    goals=np.stack([15+y//u%10 for u in [100,10,1]]+[np.full_like(y,198)],-1)
    assert (np.diff(np.sort(goals[:,:,:3],1),axis=1)>0).all()
    assert a.shape==(len(n),len(IDENTITY),4) and w.shape==g.shape==(len(n),FULL+1)
    assert np.isfinite(g).all()
    def valid(ids):
        assert np.issubdtype(ids.dtype,np.integer)
        assert ((ids>=0)&(ids<151936)).all()
    valid(a)
    valid(w)
    digit=(15<=w)&(w<=24)
    assert ((w==goals[:,3,0,None])==(g>=0))[digit&(g!=0)].all()
    expected={"joint_id","replay_id","joint_replay"}
    check={j:(sum if j in expected else max)(p["checks"][j] for p in batches)
           for j in batches[0]["checks"]}
    assert check["function"]<.0003 and check["endpoints"]<.006
    assert check["joint_id"]==int((w[:,-1]!=a[:,-1,0]).sum())
    stats={}
    for k in batches[0]["stats"]:
        mean={}
        for j in batches[0]["stats"][k]:
            x=np.concatenate([p["stats"][k][j] for p in batches])
            assert x.shape==(len(n),) and (x>=0).all() and np.isfinite(x).all()
            mean[j]=float(np.sqrt(x.mean()))
        stats[k]=mean
    return obj,n,w,g,a,goals,check,stats


def result(tag,choice=None):
    obj,n,w,g,a,y,check,stats=load(tag)
    test=tag!="dev"
    if not test:
        choice=choose(w,g,y[:,3,0])
    assert obj["chosen"]==choice
    ok=(a[:,:4]==y).all((1,2))
    hit=w==y[:,3,0,None]
    summary=dict(size=len(n),ok=int(ok.sum()),left=len(set(n[ok])),checks=check,stats=stats,
                 choice=choice,ordinary=(a[:,:4]==y).all(-1).sum(0).tolist())
    print(tag,choice,len(n),ok.sum(),check,flush=True)
    summary["mask"]={}
    for k,valid in (("all",np.ones(len(n),bool)),("eligible",ok)):
        score=hit[valid].sum(0)
        retained=(hit[valid]&hit[valid,-1:]).sum(0)
        margin=g[valid].mean(0)
        summary["mask"][k]=dict(n=int(valid.sum()),score=score.tolist(),keep=retained.tolist(),
            gap=margin.tolist(),digit=shapley(score.astype(float)),lead=shapley(margin))
    if not test:return summary
    design=plans(choice)
    assert obj["plans"]=={k:list(v)for k,v in design.items()}
    u=np.concatenate([p["answers"]for p in obj["parts"]])
    assert u.shape==(len(n),len(design),4)
    assert np.issubdtype(u.dtype,np.integer) and ((u>=0)&(u<151936)).all()
    mismatch=0
    hit={}
    arms={}
    for j,(label,(mode,m)) in enumerate(design.items()):
        cur=u[:,j]
        if mode=="mask":mismatch+=int((cur[:,0]!=w[:,m]).sum())
        exact=(cur[:,None,:]==y).all(-1)
        new=hit[label]=exact[:,3]
        win=int((ok&new&~hit["full"]).sum())
        lost=int((ok&~new&hit["full"]).sum())
        same=(cur==u[:,0]).all(1)
        arms[label]=dict(first=int((cur[ok,0]==y[ok,3,0]).sum()),clean=exact[ok].sum(0).tolist(),
                         all=exact.sum(0).tolist(),gain=win,loss=lost,same=int(same[ok].sum()))
    assert check["replay_id"]==mismatch
    assert check["joint_replay"]==int((a[:,-1]!=u[:,0]).any(1).sum())
    summary["arms"]=arms
    summary["left_edit"]=int((a[ok,4]==y[ok,1]).all(-1).sum())
    summary["right_edit"]=int((a[ok,5]==y[ok,2]).all(-1).sum())
    pair=uncertainty(n[ok])
    effects=[("full",k)for k in ("none","p95","best","stop_all","just_cross","cross","without_cross","except20")]
    for s in SITES:
        effects.append(("full","omit_"+s))
        if s!="H8":
            effects.extend([("full","stop_"+s),("omit_"+s,"stop_"+s)])
    summary["differences"]={p+"-"+q:pair(hit[p][ok],hit[q][ok]) for p,q in effects}
    print("local site     only drop stop both")
    for k in SITES:
        print(k,*[int((hit[op+k]&ok).sum()) for op in ("only_","omit_","stop_","both_") if op+k in hit])
    for k in ("full","none","p90","p95","p99","best","stop_all","cross","gate","norm",
               "without_cross","without_gate","without_norm","just_cross","except20"):
        print(k,arms[k]["first"],arms[k]["clean"][-1],arms[k]["all"][-1])
    # Illustrate a case where the selected mask retains a success and one it misses.
    # Prefer the first example that distinguishes the M20 comparisons if present.
    summary["examples"]={}
    view=["full","none","p95","only_M20","omit_M20","stop_M20","both_M20","just_cross"]
    for label,flag in (("keep",hit["p95"]),("miss",~hit["p95"])):
        chosen=ok&hit["full"]&flag
        diff=chosen&(hit["omit_M20"]^hit["stop_M20"])
        if not chosen.any():continue
        i=int(np.flatnonzero(diff if diff.any() else chosen)[0])
        summary["examples"][label]=dict(index=i,row=obj["rows"][i],
              ids={k:u[i,list(design).index(k)].tolist()for k in view})
    return summary


def num(v):
    return f"{v:.2f}"


def tables(data):
    tests=[k for k in data if k!="dev"]
    masks={"Off":0,"Full":FULL,**data["dev"]["choice"]}
    selection=[]
    for label,m in masks.items():
        r=[label,len(names(m)),"All" if m==FULL else ", ".join(names(m)) or "--"]
        for k,v in data.items():
            z=v["mask"]["all" if k=="dev" else "eligible"]
            r+=[z["score"][m],z["keep"][m],num(z["gap"][m])]
        selection.append(r)
    emit("selection",selection)
    emit("check",[[tag.capitalize(),p["size"],p["ok"],p["left"],*p["ordinary"],
        *[f"{p['checks'][k]:.2g}"for k in ("function","additive","joint")],p["checks"]["joint_id"],
        p["checks"].get("replay_id","--"),p["checks"].get("joint_replay","--")]for tag,p in data.items()])
    phi=[]
    for k in SITES:
        r=[k]
        for tag,p in data.items():
            clean=p["mask"]["eligible" if tag!="dev" else "all"]
            raw=p["mask"]["all"]
            pairs=[(clean,"digit"),(clean,"lead")]
            if tag!="dev":pairs.extend([(raw,"digit"),(raw,"lead")])
            r.extend(num(z[t][k]) for z,t in pairs)
        phi.append(r)
    emit("phi",phi)
    if not tests:return
    sites,extra,norms,effects,scores,examples=[],[],[],[],[],[]
    for k in SITES:
        row=[k]
        for tag in tests:
            a=data[tag]["arms"]
            for op in ("only_","omit_","stop_","both_"):
                r=a.get(op+k)
                row+=[r["first"],r["clean"][3]] if r else ["--","--"]
        sites.append(row)
    for tag in tests:
        p=data[tag]
        key=tag.capitalize()
        for label,s in p["stats"].items():
            norms.append([key,label,*[num(s[k]) if k in s else "--"for k in (
                          "source","response","joint","cross","gate","norm")]])
        for label,r in p["arms"].items():
            row=[key,label.replace("_"," "),r["first"],*r["clean"],r["all"][-1],r["gain"],r["loss"],r["same"]]
            if label in masks or label in ("none","full","stop_all","just_cross","except20",
                                        *COMPONENTS,*["without_"+v for v in COMPONENTS]):
                extra.append(row)
            else:scores.append(row)
        for label,r in p["differences"].items():
            if "M20" in label or "M16" in label or label in ("full-p95","full-best","full-none",
                "full-stop_all","full-just_cross","full-cross","full-without_cross","full-except20"):
                effects.append([key,*label.replace("_"," ").split("-"),*r])
        for kind,ex in p["examples"].items():
            def digits(tok):
                if 198 not in tok:return "--"
                return "".join(str(i-15) if 15<=i<=24 else "*" for i in tok[:tok.index(198)]) or "--"
            examples.append([key,kind,*ex["row"],*[digits(v)for v in ex["ids"].values()]])
    for label,body in (("sites",sites),("extra",extra),("norms",norms),("effects",effects),("examples",examples)):
        emit(label,body)
    for tag in tests:emit(tag+"_sites",[r[1:]for r in scores if r[0]==tag.capitalize()])


def main():
    data={}
    for tag in PARTS:
        if "--partial" in sys.argv and not (HERE/"data"/f"sources_{tag}.json.gz").exists():continue
        data[tag]=result(tag,None if tag=="dev" else data["dev"]["choice"])
    if "dev" in data:
        tables(data)
        (HERE/"source_summary.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()

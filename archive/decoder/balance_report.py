"""Check the answer cancellation constraints and score intervention outcomes."""
from collections import defaultdict
import json,sys
import numpy as np
from balance_plan import plan,LABELS,PARTS,RULES,SITES,STAGES,NAMES,QUESTIONS
from factorizations_report import paired,table,count,decode,PROMPTS,DATA,HERE,REV,DIGEST
from neutral_report import through_newline

def evaluate(tag,d,tab):
    ids,groups,labels,_,w=d
    lead=tag[0].upper()
    with np.load(DATA/f"balance_{tag}.npz") as f:
        meta=json.loads(f["meta"].item())
        assert meta["revision"]==REV and meta["sha256"]==DIGEST and meta["tag"]==tag
        assert meta["prefix"]==PROMPTS[tag] and meta["questions"]==QUESTIONS
        assert meta["sites"]==SITES and meta["methods"]==NAMES and meta["labels"]==labels
        assert meta["ids"]==ids.tolist() and meta["stages"]==STAGES
        y,gap,err,l,m=[f[k] for k in ("ids","gap","err","length","full")]
        assert np.allclose(w,f["weights"],atol=1.e-11,rtol=0)
    assert y.shape==gap.shape==(2,43,320,4)
    assert y.min()>=0 and y.max()<151936 and y.dtype==np.int32
    assert err.shape==(48,10,32) and l.shape==(48,4,2,18) and m.shape==(48,18)
    assert all(np.isfinite(x).all() and x.min()>=0 for x in (gap,l,m,err))
    assert (l>0).all() and (m>0).all()
    cos=(m[:,None,:]**2-(l*l).sum(2))/(2*l[:,:,0]*l[:,:,1])
    assert np.max(abs(cos))<=1+1.e-12
    with np.load(DATA/f"factorizations_{tag}.npz") as f:
        assert np.array_equal(y[:,:3],f["ids"][[8,9],:3])
        assert np.allclose(err[:,:2]/10,f["err"][:,1:3],atol=1.e-9,rtol=1.e-8)
    goal=np.prod(np.array(QUESTIONS)[ids],axis=1)
    target=np.array([int(str(i)[0])+15 for i in goal])
    first=y[:,:,:,0]==target
    exact=decode(y)==goal
    same=(through_newline(y)==through_newline(y[:,:1])).all(-1)
    assert (exact<=first).all()
    error=err.sum(2)/err[:,:1].sum(2)
    rel=l/m[:,None,None,:]
    coef=(w*w).sum(-1)
    frac=coef[:,0]/coef.sum(1)
    out={"ties":count(gap==0),"errors":error.tolist(),"lengths":rel.tolist(),
         "cosine":cos.tolist(),"coefficient":frac.tolist(),"scores":{}}
    for j,k in enumerate(STAGES):
        if k in SITES:
            for h,label in enumerate(LABELS):
                row=[lead,k,label]
                for v in (frac[h],*rel[j,h],cos[j,h]):
                    row.extend(f"{i:.3f}" for i in (v.min(),v.mean(),v.max()))
                tab["sizes"].append(row)
        tab["error"+k[0]].append([lead,k,*[f"{i:.3f}" for i in error[j,1:]]])
    compare=paired(np.repeat(groups,10))
    for i,k in enumerate(SITES):
        for j,name in enumerate(NAMES):
            line=name.split() if j>=3 else [name,"--","--"]
            totals=[count(x[i,j]) for x in (first,exact,same)]
            record=out["scores"][k+" "+name]=dict(scores=totals)
            diff=record["add"]=compare(exact[i,j],exact[i,1])
            df=record["full"]=compare(exact[i,j],exact[i,0])
            tab["score"+lead+k].append([*line,*totals,*diff[:2],*df[:2]])
        for key in LABELS:
            r,h=[NAMES.index(f"{key} {p} Add") for p in PARTS]
            for label,u,v in [("W vs A",r,1),("C vs A",h,1),("W vs C",r,h),("D vs C",2,h)]:
                gain=compare(exact[i,u],exact[i,v])
                out["scores"][k+" "+key+" "+label]=gain
                tab["compare"+lead].append([lead,k,key,label,*gain[:2],*[f"{x:.1f}" for x in gain[2:]]])
        print(tag,k,"first / exact / same",flush=True)
        for name in NAMES[:13]:
            print(name,out["scores"][k+" "+name]["scores"],flush=True)
    return out

def main(partial):
    d=plan(check=True)
    out={"pairs":d[2],"methods":NAMES,"stages":STAGES}
    tab=defaultdict(list)
    for tag in ("original","new"):
        if partial and not (DATA/f"balance_{tag}.npz").exists():continue
        out[tag]=evaluate(tag,d,tab)
    if partial:return
    for k,lines in tab.items():table("balance_"+k,lines)
    (HERE/"balance_results.json").write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")

if __name__=="__main__":main("--partial" in sys.argv)

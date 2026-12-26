"""Which prediction requires each term? Check the cache and the earlier replay."""
import json
import gzip
import sys

import numpy as np

from source_plan import HERE,PARTS,PREFIXES,SITES,rows
from competition_report import uncertainty
from token_plan import QUERIES,EXTRA,COMBINED,COMMON,design,counterparts
from checkpoints import MODELS


def table(name,body):
    lines=[" & ".join(map(str,row))+r" \\" for row in body]
    (HERE.parent/"tables"/f"timed_{name}.tex").write_text("\n".join(lines)+"\n")


def record(name):
    return json.loads(gzip.decompress((HERE/"data"/(name+".json.gz")).read_bytes()))


def count(x):
    return int(np.count_nonzero(x))


def analyze(tag):
    obj=record("token_sources_"+tag)
    earlier=record("sources_"+tag)
    assert (obj["meta"]["model"],obj["meta"]["revision"])==MODELS["q25"]
    assert obj["meta"]==earlier["meta"] and obj["tag"]==earlier["tag"]==tag
    assert obj["rows"]==earlier["rows"]==rows(tag)
    assert obj["prefix"]==earlier["prefix"]==PREFIXES[tag] and obj["batch"]==earlier["batch"]
    jobs=design()
    assert obj["design"]=={k:list(v)for k,v in jobs.items()}
    n,b,m,d=np.asarray(obj["rows"]).T
    y=np.stack([n*b,m*b,n*d,m*d],1)
    goal=np.stack([15+y//u%10 for u in (100,10,1)]+[np.full_like(y,198)],-1)
    assert (np.diff(np.sort(goal[:,:,:3],1),axis=1)>0).all()
    ordinary=np.concatenate([p["ordinary"]for p in obj["parts"]])
    assert np.array_equal(ordinary,np.concatenate([p["ordinary"]for p in earlier["parts"]]))
    ok=(ordinary[:,:4]==goal).all((1,2))
    original=np.concatenate([p["answers"]for p in earlier["parts"]])
    result=np.concatenate([p["ids"]for p in obj["parts"]])
    score=np.concatenate([p["scores"]for p in obj["parts"]])
    assert result.shape==(len(n),len(jobs),4) and score.shape==(*result.shape,10)
    assert np.issubdtype(result.dtype,np.integer) and ((result>=0)&(result<151936)).all()
    predict=((result>=15)&(result<=24))
    assert np.isfinite(score).all() and np.all((score.argmax(-1)+15)[predict]==result[predict])
    ref=result[:,0]
    mismatch=count((ordinary[:,-1]!=ref).any(-1))
    assert mismatch==sum(p["checks"]["same"]for p in obj["parts"])
    assert not any(p["checks"]["prefix"]for p in obj["parts"])
    assert max(p["checks"]["function"]for p in obj["parts"])<.0003
    baseline={}
    for i,j in counterparts().items():
        diff=(result[:,list(jobs).index(i)]!=original[:,list(earlier["plans"]).index(j)]).any(-1)
        baseline[i]=np.flatnonzero(diff).tolist()
    target=goal[:,3,:]
    correct=ref==target
    joints=ok&correct.all(-1)
    prefix=[ok&correct[:,:i].all(-1)for i in range(4)]
    status=dict(size=len(n),eligible=count(ok),left=len(set(n[ok])),complete=count(joints),
                mismatch=mismatch,baseline=baseline,conditions={},effects={},prefix=list(map(count,prefix)))
    changes=uncertainty(n[ok])
    hits={}
    for j,(name,(q,site,op)) in enumerate(jobs.items()):
        v=result[:,j]
        pos="EHT".index(q[0]) if q and q!="W" else 0
        assert np.array_equal(v[:,:pos],ref[:,:pos])
        match=v==target
        exact=hits[name]=match.all(-1)
        digit=score[:,j,:3].copy()
        index=target[:,:3,None]-15
        true=np.take_along_axis(digit,index,axis=-1)[:,:,0]
        np.put_along_axis(digit,index,-np.inf,axis=-1)
        gap=true-digit.max(-1)
        val=status["conditions"][name]=dict(all=count(exact),eligible=count(exact&ok),
          kept=count(joints&exact),same=count((ref==v).all(1)&ok),
          predicted=[count(match[:,i]&prefix[i])for i in range(4)],
          held=[count(match[:,i]&joints)for i in range(4)],
          prefix=[count(match[:,:i+1].all(-1)&ok)for i in range(4)],
          margin=[float(gap[prefix[i],i].mean())for i in range(3)])
        if q in ("E","H","T"):
            assert val["predicted"][pos]==val["prefix"][pos]
    for query in QUERIES:
        for u in ("M20","M21","M22"):
            x,y=[query+"_"+m+"_"+u for m in ("omit","stop")]
            status["effects"][x]=changes(hits[x][ok],hits[y][ok])
        for mode in ("omit","stop"):
            for i,j in ((20,21),(20,22),(21,22)):
                x,y=[query+"_"+mode+"_M"+str(k)for k in (i,j)]
                status["effects"][x+"-"+y]=changes(hits[x][ok],hits[y][ok])
    return status


def main():
    data={}
    for tag in PARTS[1:]:
        if "--partial" in sys.argv and not (HERE/"data"/f"token_sources_{tag}.json.gz").is_file():continue
        s=data[tag]=analyze(tag)
        print(tag,s["eligible"],s["prefix"],s["complete"],{k:v for k,v in s["baseline"].items()if v})
        for site in ("M19","M20","M21","M22","M23","all"):
            print(site,[[s["conditions"][q+"_"+mode+"_"+site]["eligible"]for mode in COMMON]
                        for q in QUERIES])
    checks,subsets,compare,impact=[],[],[],[]
    for tag,s in data.items():
        k=tag.capitalize()
        a=s["conditions"]
        checks.append([k,s["size"],s["eligible"],s["left"],*s["prefix"][1:],s["complete"],
            a["full"]["all"],s["mismatch"],len(s["baseline"]),sum(map(len,s["baseline"].values()))])
        rows_out,rows_keep=[],[]
        for site in (*SITES,"all"):
            for op in (*COMMON,"just"):
                if "E_"+op+"_"+site not in a:continue
                row=[site,op]
                retained=[site,op]
                for j,q in enumerate(QUERIES):
                    r=a[q+"_"+op+"_"+site]
                    if j<3:
                        row.extend([r["predicted"][j],r["eligible"],r["all"]])
                        retained.extend([r["held"][j],r["kept"],f"{r['margin'][j]:.2f}"])
                    else:
                        row.extend([r["eligible"],r["all"]])
                        retained.extend([r["kept"],r["same"]])
                rows_out.append(row)
                rows_keep.append(retained)
        table(tag,rows_out)
        table(tag+"_kept",rows_keep)
        for q in ("E","H","T",*EXTRA,"W"):
            subset=[k,q]
            for op in COMBINED:
                r=a[q+"_"+op+"_all"]
                subset.extend([r["eligible"],r["all"],r["kept"]])
            subsets.append(subset)
        for q in QUERIES:
            for u in ("M20","M21","M22"):
                key=q+"_omit_"+u
                other=q+"_stop_"+u
                compare.append([k,q,u,a[key]["eligible"],a[other]["eligible"],*s["effects"][key]])
    for site in (*SITES,"all"):
        for op in COMMON:
            if "E_"+op+"_"+site not in data["original"]["conditions"]:continue
            row=[site,op]
            for tag,s in data.items():
                row+=[s["conditions"][q+"_"+op+"_"+site]["eligible"]for q in QUERIES]
            impact.append(row)
    for name,body in (("checks",checks),("subsets",subsets),("compare",compare),("impact",impact)):
        table(name,body)
    (HERE/"token_summary.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()

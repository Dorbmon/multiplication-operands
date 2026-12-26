"""Count successful free transfers with the MLP changes restricted."""
import gzip
import json
import sys

import numpy as np

from settings import HERE,ROOT,TAGS,DEMO,snapshot,trial
from nonlinear import LAYERS
from follow_plan import arms,cases,masks,prefix

DISPLAY=dict(read="Read",hold="Hold",linear="Linear",direct="Explicit",rebuilt="Rebuilt",
             gate="Gate",cross="Product",quadratic="Quadratic",first="First",later="Later",
             early="Through M20",late="After M20",response="Selected",removed="Remove",
             change="Activity",pivot="QR",random0="Random 1",random1="Random 2",random2="Random 3")


def count(x):
    return int(np.count_nonzero(x))


def token(values):
    return np.asarray([[15+int(t) for t in str(v)]+[198] for v in values])


def compare(pred,ref):
    return (pred==ref).all(1)


def read(tag):
    obj=snapshot("follow_"+tag)
    assert obj["meta"]==trial(tag)["meta"] and obj["prefix"]==prefix(tag)==trial(tag)["prefix"]
    assert obj["tag"]==tag and obj["masks"]=={str(k):v for k,v in masks().items()}
    panel=cases()
    assert panel==obj["cases"] and len(panel)==2510
    names=["clean","target",*arms()]
    assert obj["conditions"]==names
    bs=obj["bs"]
    data=obj["data"]
    assert len(data)==(len(panel)+bs-1)//bs
    for i,z in enumerate(data):
        assert np.shape(z["ids"])==(len(names),min(bs,len(panel)-i*bs),4)
    ids=np.concatenate([z["ids"] for z in data],axis=1)
    scores=np.concatenate([z["scores"] for z in data],axis=1)
    assert ids.shape==(len(names),len(panel),4)
    assert scores.shape==ids.shape+(11,) and np.isfinite(scores).all()
    known=np.asarray([*range(15,25),198])
    use=np.isin(ids,known)
    assert np.array_equal(known[scores.argmax(-1)][use],ids[use])
    for z in (scores,ids):
        runs=dict(zip(names,z))
        assert np.array_equal(runs["read"],runs["identity"])
        for k in ["later"]:
            assert np.array_equal(runs["read"][:,0],runs[k][:,0])
        assert np.array_equal(runs["first"][:,0],runs["linear"][:,0])
    y=dict(zip(names,ids))
    dis=np.concatenate([z["distance"] for z in data])
    norms=np.concatenate([z["sizes"] for z in data],axis=2)
    assert dis.shape==(2510,) and np.all(dis>0)
    assert norms.shape==(4,8,2510,6) and np.all(np.isfinite(norms)) and norms.min()>=0
    assert np.all(norms[...,4] <= norms[...,2]+norms[...,3]+1.e-4)
    prior={}
    if tag=="original":
        with gzip.open(ROOT/"circuit"/"data"/"paths_test.json.gz") as file:
            old=json.load(file)
        assert obj["meta"]==old["meta"] and old["pairs"]==panel
        for name,k in (("target","target"),("clean","clean"),("read","edited"),("hold20","block")):
            ref=np.array(old["arms"][k])[:,:4]
            prior[name]=int(np.sum(~compare(y[name],ref)))
    return y,dis,norms,prior


def interval(x,n):
    names,which=np.unique(n,return_inverse=True)
    b=np.bincount(which)
    w=np.random.default_rng(25866).multinomial(len(b),np.ones(len(b))/len(b),10000)
    diff=np.stack(list(x.values()),axis=1)
    z=np.stack([np.bincount(which,weights=a) for a in diff.T],axis=1)
    q=np.percentile(100*(w@z)/(w@b)[:,None],[2.5,97.5],axis=0)
    return {name:dict(gain=count(d>0),loss=count(d<0),points=float(100*d.mean()),low=float(lo),high=float(hi))
            for name,d,(lo,hi) in zip(x,diff.T,q.T,strict=True)}


def assess(tag):
    y,dis,norms,prior=read(tag)
    n,b,d=np.array(cases()).T
    base,goal=token(n*b),token(n*d)
    main=y["read"]
    eligible=compare(y["clean"],base)&compare(y["target"],goal)
    other=np.array([(i,j) not in DEMO[tag] and (i,k) not in DEMO[tag] for i,j,k in cases()])
    groups=dict(all=np.ones_like(n,dtype=bool),clean=eligible,other=other)
    groups.update(equal=goal[:,0]==base[:,0],different=goal[:,0]!=base[:,0],
                  close=abs(d-b)==1,distant=abs(d-b)>=4,small=np.minimum(b,d)<=3,
                  larger=np.minimum(b,d)>=4)
    pos=np.argsort(dis,kind="stable")
    for j,part in enumerate(np.array_split(pos,4)):
        groups[f"q{j+1}"]=np.isin(np.arange(len(n)),part)
    hits={k:compare(v,goal) for k,v in y.items()}
    report=dict(deviation=prior,panels={},diagnostics={})
    for p,mask in groups.items():
        scores={}
        for name,z in y.items():
            ok=mask&hits[name]
            scores[name]=dict(exact=count(ok),first=count(mask&(z[:,0]==goal[:,0])),
                two=count(mask&compare(z[:,:2],goal[:,:2])),kept=count(ok&hits["read"]),
                original=count(mask&compare(z,base)),same=count(mask&compare(z,main)))
        item=dict(n=count(mask),left=len(np.unique(n[mask])),scores=scores,
                  minimum=float(dis[mask].min()),maximum=float(dis[mask].max()))
        if p in ("all","clean"):
            for a in ("read","linear","response"):
                item["vs_"+a]=interval({name:h[mask].astype(float)-hits[a][mask] for name,h in hits.items()},n[mask])
        report["panels"][p]=item
    for j in range(4):
        for i in LAYERS:
            m=norms[j,i-16]
            report["diagnostics"][str(j)+"_"+str(i)]=dict(mean=m.mean(0).tolist(),
                        rel=float(np.linalg.norm(m[:,5])/np.linalg.norm(m[:,0])))
    return report


def table(name,data):
    path=ROOT/"tables"/("follow_"+name+".tex")
    path.write_text("".join(" & ".join(map(str,row))+r" \\"+"\n" for row in data))


def render(data):
    total,single,parts,comparison,norms=[],[],[],[],[]
    def item(key,p,name="all"):
        return data[key]["panels"][p][name]
    for k,record in data.items():
        rows=record["panels"]["all"]["scores"]
        print(k,record["deviation"],{s:y["exact"] for s,y in rows.items()})
        for p,z in record["panels"].items():
            if p=="other":continue
            fields=["read","linear","gate","cross","response","lose20","hold20"]
            tag=dict(all="All",clean="Clean",equal="Same initial",different="Other initial",
                     close="Distance 1",distant="Distance $\\geq 4$",small="Min. $\\leq 3$",
                     larger="Min. $\\geq 4$").get(p,p.upper())
            parts.append([k.capitalize(),tag,z["n"],f'{z["minimum"]:.2f}',f'{z["maximum"]:.2f}',
                          *[z["scores"][s]["exact"] for s in fields]])
    for k,title in DISPLAY.items():
        values=[title]
        for tag in data:
            s=item(tag,"all","scores")[k]
            values+=[s[t] for t in ("first","two","exact","kept","same","original")]
        total.append(values)
        if k!="read":
            row=[title]
            for tag in data:
                z=item(tag,"all","vs_read")[k]
                row.extend([z["gain"],z["loss"],*[f'{z[t]:.1f}' for t in ("points","low","high")]])
            comparison.append(row)
    for i in LAYERS:
        s=str(i)
        single.append([i,*[item(t,"all","scores")[q+s][m] for t in data for q in ("lose","keep","hold")
                           for m in ("first","exact")]])
        for t in range(4):
            stats=data["original"]["diagnostics"][str(t)+"_"+s]
            norms.append([i,t,*[f"{a:.4f}" for a in stats["mean"]],f'{100*stats["rel"]:.2f}'])
    for name,records in dict(total=total,layers=single,parts=parts,paired=comparison,norm=norms).items():
        table(name,records)


def main(partial=False):
    data={tag:assess(tag) for tag in TAGS if not partial or (HERE/"data"/("follow_"+tag+".json.gz")).exists()}
    assert data
    render(data)
    (HERE/"follow_results.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

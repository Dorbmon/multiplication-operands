"""Preservation and redirection using a single other pair of high digits."""
from collections import defaultdict
import json,sys
import numpy as np
from witnesses_plan import METHODS,SITES,plan,shifts
from factorizations_plan import QUESTIONS,ACTIVE,ADD,IJ,A,B
from factorizations_report import paired,table,count,decode,PROMPTS,DATA,HERE,REV,DIGEST

def digits(x):
    assert np.all((10<=x)&(x<=999))
    return 15+np.where(x>=100,x//100,x//10)

def split(d):
    ids,groups,labels,where,source,same,_=d
    n,b=np.array(QUESTIONS)[ids].T[:,:,None]
    i,u=n//10,n%10
    c,e=np.repeat(source,10,0).transpose(2,0,1)
    p,q=i*b,c*e
    old,new=n*b,10*q+u*b
    left,right=10*q+u*c,10*q+u*e
    self_idx=np.arange(len(ids))
    match=np.repeat(same,10)
    equal=q==p
    assert np.array_equal(equal,np.arange(44)==match[:,None])
    away=(c!=i)&(c!=b)&(e!=i)&(e!=b)
    assert away[self_idx,match].all()
    square=c==e
    alt=away&(square==square[self_idx,match,None])
    def nearest(mask):
        cost=np.where(mask&~equal,100*np.abs(p-q)+q,100000)
        assert (cost.min(1)<100000).all()
        return cost.argmin(1)
    near=nearest(True)
    like=nearest(alt)
    same_first=(digits(old)==digits(new))&((old>=100)==(new>=100))&(old//10%10!=new//10%10)
    narrow=same_first[self_idx,near]
    assert narrow.any()
    strict=away&(u>0)&(old>=100)&(new>=100)&(new!=old)&(left!=old)&(right!=old)
    assert (left[strict]!=new[strict]).all() and (right[strict]!=new[strict]).all()
    assert ((left==right)==square)[strict].all()
    assert np.array_equal(strict&same_first,strict&(old//100==new//100))
    double=(q[:,:,None]==q[:,None,:])&np.triu(np.ones((44,44),bool),1)
    assert (double.sum((1,2))==8).all()
    return dict(index=self_idx,group=np.repeat(groups,10),match=match,
                control={"Near":near,"Like":like,"Within":near},narrow=narrow,
                old=old,new=new,left=left,right=right,q=q,twins=np.nonzero(double),
                sets={"All":~equal,"Strict":strict,"Within":strict&same_first})

def validate(d):
    # Compare against explicit arithmetic averages after fitting each
    # additive model separately. Include squares and both orientations.
    ids,groups,labels,where,source,same,_=d
    x=np.random.default_rng(8851).normal(size=(81,10,3))
    trial=dict(shifts(x,d))
    for j,g in enumerate(groups):
        train=np.ones(81,bool)
        train[where[groups==g]]=False
        for u in (0,3,9):
            coeff=np.linalg.lstsq(ADD[train],x[train,u],rcond=1.e-11)[0]
            base=ADD[where[j]]@coeff
            for k in [0,23,same[j]]:
                c,e=source[j,k]
                other=(A==c)&(B==e)|(A==e)&(B==c)
                corrections=[]
                for t in range(10):
                    if t==u:continue
                    r=np.linalg.lstsq(ADD[train],x[train,t],rcond=1.e-11)[0]
                    corrections.extend(x[other,t]-ADD[other]@r)
                single=base+np.mean(corrections,axis=0)
                assert np.array_equal(trial["Single"][1+k,j*10+u],single.astype("f4"))

def read(tag,d,tab):
    ids,_,labels,where,source,same,_=d
    with np.load(DATA/f"witnesses_{tag}.npz") as f:
        meta=json.loads(f["meta"].item())
        assert meta["revision"]==REV and meta["sha256"]==DIGEST and meta["tag"]==tag
        assert meta["prefix"]==PROMPTS[tag] and meta["questions"]==QUESTIONS
        assert meta["sites"]==SITES and meta["methods"]==METHODS and meta["labels"]==labels
        assert meta["ids"]==ids.tolist() and meta["source"]==source.tolist() and meta["same"]==same.tolist()
        y,gap=f["ids"],f["gap"]
    assert y.shape==gap.shape==(10,45,320,4)
    assert y.min()>=0 and y.max()<151936 and y.dtype==np.int32
    assert np.isfinite(gap).all() and gap.min()>=0
    y=y.reshape(2,5,45,320,4).swapaxes(2,3)
    with np.load(DATA/f"factorizations_{tag}.npz") as f:
        prev=f["ids"][[ACTIVE.index(s) for s in SITES]]
    assert (y[:,:,:,0]==prev[:,None,0]).all()
    ix=np.arange(320)
    for m,k in ((1,3),(2,0),(3,0)):
        assert (y[:,m][:,ix,1+np.repeat(same,10)]==prev[:,k]).all()
    tab["check"].append([tag[0].upper(),y.size//4,count(gap==0),count(decode(y)==-1)])
    return y[:,:,:,1:]

def compare(x,s,tabs,prefix):
    a,b,c=s["index"],s["match"],s["group"]
    y=decode(x)
    old,new=s["old"],s["new"]
    same=y==old
    hit=y==new
    other=(y==s["left"])|(y==s["right"])
    first=x[:,:,0]==digits(new)
    assert (hit<=first).all()
    result={"preserve":{},"change":{},"both":{}}
    for key,choice in s["control"].items():
        keep=s["narrow"] if key=="Within" else np.ones(320,bool)
        reference,control=same[a,b][keep],same[a,choice][keep]
        q=paired(c[keep])(reference,control)
        row=[count(keep),count(reference),count(control),count(hit[a,choice]&keep),*q]
        result["preserve"][key]=row
        tabs["match"].append([*prefix,key,*row[:6],*[f"{t:.1f}" for t in row[6:]]])
    i,j,k=s["twins"]
    assert (new[i,j]==new[i,k]).all()
    for label,eligible in s["sets"].items():
        keys=[hit,same,first,other]
        pair=(eligible[i,j]&eligible[i,k])
        anyhit=(hit[i,j]|hit[i,k])
        agree=(y[i,j]==y[i,k])&(y[i,j]!=-1)
        twinrow=[count(pair),count(pair&anyhit),count(pair&agree),
                 *[count(pair&v[i,j]&v[i,k]) for v in keys[:3]]]
        row=[count(eligible),*[count(eligible&v) for v in keys]]
        assert not (eligible&hit&same).any()
        if label!="All":assert not (eligible&other&(hit|same)).any()
        result["change"][label]=row
        result["both"][label]=twinrow
        tabs["change"].append([*prefix,label,*row,*twinrow])
    return result

def main(partial):
    d=plan()
    validate(d)
    s=split(d)
    output={"controls":{k:v.tolist() for k,v in s["control"].items()}}
    tabs=defaultdict(list)
    for tag in ("original","new"):
        if partial and not (DATA/f"witnesses_{tag}.npz").exists():continue
        full=read(tag,d,tabs)
        out=output[tag]={}
        for i,site in enumerate(SITES):
            for j,method in enumerate(METHODS):
                key=site+" "+method
                r=out[key]=compare(full[i,j],s,tabs,[tag[0].upper(),site,method])
                print(tag,key,r["preserve"]["Near"][:4],r["change"]["Strict"],r["both"]["Strict"])
    if partial:return
    for kind,records in tabs.items():
        if kind=="check":table("witness_"+kind,records)
        else:
            for lead in "ON":table("witness_"+kind+lead,[row for row in records if row[0]==lead])
    (HERE/"witnesses_results.json").write_text(json.dumps(output,allow_nan=False,indent=2)+"\n")

if __name__=="__main__":main("--partial" in sys.argv)

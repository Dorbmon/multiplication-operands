"""Paired M20 write changes with opposing left and right factors."""
from collections import defaultdict
import json,sys
import numpy as np

from order_plan import pairs,MASKS
from trace_plan import choose
from digit_space_report import (PROMPTS,DATA,HERE,test,decode,REV,DIGEST,count,table)

IX=np.array(pairs())
LOW,HIGH=IX.T
N,B=np.array(test()).T
PRODUCT=N*B
SIZE=PRODUCT[HIGH]-PRODUCT[LOW]
UP_LEFT=N[LOW]<N[HIGH]
UP_RIGHT=B[LOW]<B[HIGH]
TENS=PRODUCT//10%10
CHANGED=TENS[LOW]!=TENS[HIGH]
GROUPS={"Left":CHANGED&~UP_RIGHT,"Right":CHANGED&~UP_LEFT,
        "Both":CHANGED&UP_RIGHT&UP_LEFT,"Units":~CHANGED&(SIZE>0),"Equal":SIZE==0}
assert (SIZE>=0).all() and (PRODUCT[LOW]//100==PRODUCT[HIGH]//100).all()
assert np.all(np.sum(list(GROUPS.values()),axis=0)==1)
assert np.all(UP_RIGHT[SIZE==0]) and np.all((UP_LEFT|UP_RIGHT))

def read(tag,tabs):
    with np.load(DATA/f"order_{tag}.npz") as f:
        m=json.loads(f["meta"].item())
        y,gap,l,a=[f[k] for k in ("ids","gap","digits","activations")]
    assert (m["tag"],m["prefix"])==(tag,PROMPTS[tag]) and m["questions"]==test()
    assert m["pairs"]==IX.tolist() and m["masks"]==list(MASKS)
    assert (m["revision"],m["sha256"])==(REV,DIGEST)
    with np.load(DATA/f"trace_scalar_{tag}.npz") as f:
        old=json.loads(f["meta"].item())
        cells,s=choose(np.array(old["scores"]))
        assert m["cells"]==cells and m["batch"]==old["batch"]
    n=IX.size
    assert y.shape==(n,4,4) and y.dtype==np.int32 and y.min()>=0 and y.max()<151936
    assert gap.shape==(n,4,3) and l.shape==(n,4,10) and a.shape==(n,2,4)
    assert all(np.isfinite(z).all() for z in (gap,l,a)) and gap.min()>=0
    with np.load(DATA/f"digit_space_{tag}.npz") as f:
        ordinary=f["class_ids"][:,0]
    digit=(15<=y[:,:,1])&(y[:,:,1]<=24)
    assert np.array_equal(l.argmax(-1)[digit],y[:,:,1][digit]-15)
    assert (y[:,:,0]==y[:,:1,0]).all()
    assert np.array_equal(y[:,0],ordinary[IX.ravel()])
    clean=(decode(ordinary)==PRODUCT)[IX].all(1)
    tabs["checks"].append([tag[0].upper(),n,n*4,count(gap==0),count(digit),count(clean)])
    return cells,s[cells],y,l.astype("f8"),a.astype("f8"),clean

def direction(e):
    return [count(e[:,0]>0),count(e[:,1]>0),count((e>0).all(1)),
            count((e<0).all(1)),count((e==0).any(1))]

def mean(z):
    return f"{np.mean(z):.3f}" if z.size else "--"

def evaluate(tag,tabs):
    cells,slopes,y,l,a,clean=read(tag,tabs)
    lead=tag[0].upper()
    d=(a[:,1]-a[:,0]).reshape(len(IX),2,4)
    signed=d*np.sign(slopes)[None,None,:]*np.array([1,-1])[None,:,None]
    i=IX.ravel()
    j=IX[:,::-1].ravel()
    margin=l[np.arange(len(i)),:,TENS[j]]-l[np.arange(len(i)),:,TENS[i]]
    margin=margin.reshape(len(IX),2,4)
    takes=(y[:,:,1]-15==TENS[j,None]).reshape(len(IX),2,4)
    exact=(decode(y)==(PRODUCT[j]//10*10+PRODUCT[i]%10)[:,None]).reshape(len(IX),2,4)
    assert not np.any(exact&~takes)
    output={}
    for panel,selection in (("All",np.ones_like(clean)),("Clean",clean)):
        for name,use in GROUPS.items():
            active=use&selection
            n=count(active)
            z=signed[active]
            key=[lead,panel,name,n]
            line=[*key,*direction(z[:,:,0]),mean(abs(z[:,:,0])),*[
                count((z[:,:,k]>0).all(1)) for k in range(1,4)]]
            tabs["signs"].append(line)
            print("order",line,flush=True)
            output[panel+name]=dict(signs=line)
            if name in ("Equal","Units"):continue
            stats=[]
            for step,other,what in ((1,0,"C"),(2,0,"Rest"),(3,0,"All"),(3,2,"C last")):
                z=(margin[active,:,step]-margin[active,:,other])
                v=takes[active,:,step]
                e=exact[active,:,step]
                row=[*key,what,mean(z),count(z>0),count((z>0).all(1)),count((z<0).all(1)),
                     count(v),count(v.all(1)),count(e),count(e.all(1))]
                tabs["out"+lead].append(row)
                stats.append(row)
            output[panel+name]["changes"]=stats
    for distance in range(1,10):
        row=[lead,distance]
        for group in (False,True):
            z=signed[clean&(SIZE==distance)&(CHANGED==group),:,0]
            row.extend([len(z),count((z>0).all(1)),count((z<0).all(1)),mean(abs(z)),mean(z)])
        tabs["distance"].append(row)
    return output,clean,(signed[:,:,0]>0).all(1)

def main(partial):
    tables=defaultdict(list)
    data={}
    both=[]
    for tag in ("original","new"):
        if partial and not (DATA/f"order_{tag}.npz").exists():continue
        data[tag],mask,match=evaluate(tag,tables)
        both.append((mask,match))
    if partial:return
    (m,x),(n,y)=both
    for key,v in GROUPS.items():
        w=m&n&v
        tables["shared"].append([key,count(w),count(w&x),count(w&y),count(w&x&y),count(w&~x&~y)])
    for k,rows in tables.items():table("order_"+k,rows)
    data["common"]=tables["shared"]
    data["distance"]=tables["distance"]
    (HERE/"order_results.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main("--partial" in sys.argv)

"""Does the natural M20 effect pass through a previously identified scalar?"""
from collections import defaultdict
from math import comb
import json,sys
import numpy as np

import after_m20_report as previous
from after_m20_report import (SOURCES,DATA,HERE,N,B,D,grid,paired,count,decode,
                              REV,DIGEST,table,development,test,PROMPTS)
from trace_plan import choose,CELL,VARIANTS,PARTS

def read(tag,tabs):
    with np.load(DATA/f"trace_scalar_{tag}.npz") as f:
        m=json.loads(f["meta"].item())
        y,gap,logits,a,q=[f[k] for k in ("ids","gap","digits","activations","basis")]
    assert m["tag"]==tag and (m["revision"],m["sha256"])==(REV,DIGEST)
    assert m["rows"]==list(map(list,grid())) and m["questions"]==test() and m["train"]==development()
    assert m["prefix"]==PROMPTS[tag] and m["train_prefix"]==PROMPTS["original"]
    assert m["sources"]==SOURCES and m["variants"]==VARIANTS and m["components"]==list(PARTS)
    cells,slopes=choose(np.array(m["scores"]))
    assert cells==m["cells"] and len(cells)==4 and cells[0]==CELL
    assert np.allclose(m["slopes"],slopes[cells],rtol=1e-10,atol=1e-10)
    assert y.shape==(2510,3,14,4) and 0<=y.min() and y.max()<151936
    assert logits.shape==(2510,3,14,10) and gap.shape==(2510,3,14,3) and a.shape==(2510,4,4)
    assert all(np.isfinite(v).all() for v in (logits,gap,a)) and gap.min()>=0
    prev,_,cases=previous.read(tag,defaultdict(list))
    with np.load(DATA/f"after_m20_{tag}.npz") as f:
        assert m["batch"]==json.loads(f["meta"].item())["batch"] and np.array_equal(q,f["basis"])
    assert np.array_equal(y[:,:,0],prev[:,:,24]) and (y[...,:1]==prev[:,:1,24:25,:1]).all()
    assert (logits[:,0:1,0]==logits[:,:,0]).all()
    # Condition 18 has the source's own visible first prediction. Compare
    # with the common token experiment wherever that prediction is identical.
    same=prev[:,:,18,0]==prev[:,:,24,0]
    assert same[:,0].all() and np.array_equal(y[:,:,7][same],prev[:,:,18][same])
    digit=(15<=y[...,1])&(y[...,1]<25)
    assert np.array_equal(logits.argmax(-1)[digit],y[...,1][digit]-15)
    tag0=tag[0].upper()
    tabs["checks"].append([tag0,y.size//4,count(gap==0),count(digit),count(same),y.shape[0]*3])
    if tag=="original":
        for i,c in enumerate(cells):
            tabs["cells"].append([i,c,1+count(abs(slopes)>abs(slopes[c])),f"{slopes[c]:.5f}"])
    return cells,slopes[cells],a,y,logits,cases

def shares(y):
    z=np.asarray(y[:8],dtype=float)
    a=[sum((z[i+j]-z[i])/(3*comb(2,i.bit_count())) for i in range(8) if not i&j) for j in (1,2,4)]
    assert np.allclose(np.sum(a,axis=0),z[7]-z[0])
    return np.array(a)

def summarize(tag,tabs):
    cells,slopes,a,y,l,cases=read(tag,tabs)
    out=dict(cells=cells,slopes=slopes.tolist())
    lead=tag[0].upper()
    target=N*D
    orig=N*B
    want=target//10%10
    old=orig//10%10
    z=decode(y)
    first=(y[...,0]==15+target[:,None,None]//100)&(y[...,1]==15+want[:,None,None])
    hit=z==target[:,None,None]
    assert not np.any(hit&~first)
    digits=l.astype("f8")
    margin=digits[np.arange(len(y)),:,:,want]-digits[np.arange(len(y)),:,:,old]
    assert margin.shape==y.shape[:-1]
    diff=margin-margin[:,:,:1]
    # Exploratory direction check after seeing the equal-hundreds panel.
    # On opposite signs the multiplier and product move together, while
    # the tens digit moves the other way. Reverse requests reuse facts.
    grid_idx={row:i for i,row in enumerate(map(tuple,grid()))}
    reverse=np.array([grid_idx[n,d,b] for n,b,d in grid()])
    rising=D>B
    equal=target//100==orig//100
    opposed=(want-old)*(D-B)<0
    correct=y[:,0,0,0]==15+target//100
    out["opposing"]=[]
    for name,active in (("Eligible",cases["Eligible"]),("Lead",cases["Eligible"]&correct)):
        for group,test_set in (("Same",equal),("Aligned",~equal&~opposed),("Opposed",opposed)):
            mask=active&test_set&(old!=want)
            assert not (mask&equal&opposed).any()
            pair=mask&mask[reverse]&rising
            for j,key in enumerate(SOURCES):
                change=(a[:,j+1,0].astype("f8")-a[:,0,0])*slopes[0]
                ok=change*(want-old)>0
                rise=hit[:,j,2]&~hit[:,j,0]
                fall=hit[:,j,0]&~hit[:,j,2]
                row=[lead,name,group,key,count(mask),count(mask&ok),count(mask&(change==0)),
                     count(pair),count(pair&ok&ok[reverse]),count(mask&(diff[:,j,2]>0)),
                     f"{diff[mask,j,2].mean():.3f}",count(mask&rise),count(mask&fall)]
                tabs["opposing"].append(row)
                out["opposing"].append(row)
    for name,mask in cases.items():
        subset=out[name]={}
        n=count(mask)
        compare=paired(N[mask])
        for j,k in enumerate(SOURCES):
            score=hit[mask,j]
            totals=np.stack([v[mask,j].sum(0) for v in (first,hit)],1)
            effect=shares(totals)
            med=diff[mask,j].mean(0)
            data=subset[k]=dict(n=n,counts=totals.tolist(),shares=effect.tolist(),
                                margins=med.tolist(),compare={})
            tabs["focus"+lead].append([name,k,n,*totals[:8,1].tolist(),*[f"{z:.1f}" for z in effect[:,1]]])
            for p,b in ((2,0),(7,5),(7,0),(2,8),(2,9),(2,10),(6,0),(7,1)):
                values=data["compare"][f"{p}-{b}"]=compare(score[:,p],score[:,b])
                if name in ("Eligible","Agree") and b in (0,5) and p in (2,7):
                    tabs["delta"+lead].append([name,k,p,b,*values[:2],*[f"{z:.1f}" for z in values[2:]]])
            if name in ("Strict","Agree"):
                amps=a[mask,j+1].astype("f8")-a[mask,0].astype("f8")
                change=want[mask]-old[mask]
                assert (change!=0).all()
                for lidx,cell in enumerate(cells):
                    v=change*np.sign(slopes[lidx])*amps[:,lidx]
                    line=[lead,name,k,cell,n,count(change>0),count((change>0)&(v>0)),
                          count(change<0),count((change<0)&(v>0)),count(v==0),count(v>0)]
                    tabs["direction"].append(line)
                    data.setdefault("direction",[]).append(line[3:])
            if name in ("Eligible","Agree"):
                print(tag,name,k,n,totals[:8,1].tolist(),totals[8:,1].tolist(),effect[:,1].round(2),
                      data.get("direction",[None])[0],flush=True)
    for k in SOURCES:
        for i,name in enumerate(VARIANTS):
            row=[k,name]
            for subset in cases:
                r=out[subset][k]
                row.extend([*r["counts"][i],f"{r['margins'][i]:.3f}"])
            tabs["scores"+lead].append(row)
    return out

def main(partial):
    tabs=defaultdict(list)
    result=dict(variants=VARIANTS,components=PARTS)
    for tag in ("original","new"):
        if partial and not (DATA/f"trace_scalar_{tag}.npz").exists():continue
        result[tag]=summarize(tag,tabs)
    if partial:return
    assert result["original"]["cells"]==result["new"]["cells"]
    assert np.allclose(result["original"]["slopes"],result["new"]["slopes"])
    for k,v in tabs.items():table("trace_"+k,v)
    (HERE/"trace_results.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")

if __name__=="__main__":main("--partial" in sys.argv)

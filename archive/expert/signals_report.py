"""Verify H37 and H38 interventions against the full history scan."""
from collections import defaultdict
import json
from math import comb
import sys
import numpy as np

from signal_plan import SITES,PARTS,LABELS,PREVIOUS
from history_plan import (BITS,COUNT,ROOT,DATA,PROMPTS,rows,table,inputs,decode)
from history_report import effects,fmt
from checkpoints import MODELS

def previous(tag):
    h=table("history_q4_"+tag)
    assert h["rows"]==rows() and h["bits"]==list(BITS)
    prior=[]
    for p in h["parts"]:
        n=p["n"]
        a,b=[decode(p[k],dt,(COUNT,n,4)+s)[PREVIOUS] for k,dt,s in
             [("ids","<i4",()),("scores","<u2",(11,))]]
        prior.append((a,b))
    return [np.concatenate(v,axis=2) for v in zip(*prior,strict=True)]

def evidence(tag):
    meta,digest,controls,ref,scores=inputs(tag)
    record=table("signals_q4_"+tag)
    assert record["meta"]==meta and record["tag"]==tag and record["rows"]==rows()
    assert record["digest"]==digest and record["labels"]==LABELS
    assert record["sites"]==list(map(list,SITES)) and record["parts_order"]==list(PARTS)
    assert record["previous"]==PREVIOUS and len(LABELS)==192
    assert (meta["name"],meta["revision"])==MODELS["q4"]
    vocab=np.array(meta["digits"]+meta["nl"])
    assert len(set(vocab))==11 and meta["experts"]=="fixed_groups" and meta["dtype"]=="bfloat16"
    assert [p["n"] for p in record["parts"]]==[min(147-i,record["groups"]) for i in range(0,147,record["groups"])]
    prior=previous(tag)
    batches=[]
    for p in record["parts"]:
        n=p["n"]
        batch=[decode(p[k],dt,(4,192,n,4)+s) for k,dt,s in
               [("ids","<i4",()),("scores","<u2",(11,))]]
        batches.append(batch)
    ids,bits=[np.concatenate(t,axis=2) for t in zip(*batches,strict=True)]
    for a,b in zip((ids,bits),prior,strict=True):
        assert np.array_equal(a[:,[0,127]],b)
    assert ids.shape==(4,192,147,4) and (ids>=0).all() and (ids<248320).all()
    z=(bits.astype("<u4")<<16).view("<f4")
    assert np.isfinite(z).all()
    digit=np.isin(ids,vocab)
    order=np.argsort(vocab)
    winner=vocab[order][z[...,order].argmax(-1)]
    assert np.array_equal(ids[digit],winner[digit])
    n,b,d,m,r,e=np.asarray(rows()).T
    p,q,s,t=n*b,n*d,m*e,r*e
    read=np.stack([p,q,p,q],1)
    donor=np.stack([s,s,t,t],1)
    assert np.all(read%10!=donor%10)
    def tok(x):
        return vocab[np.stack((x//100,x//10%10,x%10,np.full_like(x,10)),axis=-1)]
    clean=(controls[:4]==tok(np.stack((p,q,s,t)))).all((0,2))&(controls[4]==tok(q)).all(1)
    good=(ref[0,:,:,:2]==tok(donor)[:,:,:2]).all(2)&clean[:,None]
    wanted=ids==vocab[read%10]
    wrong=ids==vocab[donor%10]
    assert not np.any(wanted&wrong)
    status=dict(clean=int(clean.sum()),prefix=int(good.sum()),groups=int(good.all(1).sum()),
                eligible_digits=int(digit.sum()),ids=int(ids.size),checked=int(prior[0].size),
                logits=int(prior[1].size))
    return status,good,wanted,wrong,np.broadcast_to(n[:,None],good.shape)

def attribution(y):
    assert y.shape==(192,3)
    weights=np.array([1/(7*comb(6,i)) for i in range(7)])
    ans=[]
    for bit in range(7):
        i=np.flatnonzero((np.arange(128)&(1<<bit))==0)
        k=np.array([int(j).bit_count() for j in i])
        gain=weights[k]@(y[i+(1<<bit)]-y[i])
        ans.append(gain.tolist())
    assert np.allclose(np.sum(ans,axis=0),y[127]-y[0],atol=1.e-8,rtol=0)
    return ans

def evaluate(tag,tabs,original=None):
    status,good,target,wrong,n=evidence(tag)
    lead=tag[0].upper()
    tabs["checks"].append([lead,*status.values()])
    result={"status":status}
    for name,take in (("All",np.ones_like(good)),("Match",good)):
        out=result[name]={}
        measure=effects(n,take)
        N=int(take.sum())
        left=len(np.unique(n[take]))
        for i,(block,other) in enumerate(SITES):
            key=str(block)+("R" if other else "K")
            got=target[i]&take
            w=wrong[i]&take
            y=np.stack([got.sum((1,2)),w.sum((1,2)),got.all(2).sum(1)],1)
            vals=y[128:160,0]
            best=int(vals.argmax())
            fixed=best if original is None else original[name][key]["best"]
            scores=out[key]=dict(count=N,left=left,all=y.tolist(),phi=attribution(y),
                                 best=best,fixed=fixed,contrasts={})
            for label,j,k in [("Lag",7,0),("Memory",120,0),("Joint",127,0),("Lag vs M",7,120)]:
                delta=scores["contrasts"][label]=measure(got[j],got[k])
                tabs["effects"+lead].append([name,key,label,N,left,*delta[:2],*[fmt(x) for x in delta[2:]]])
            inter=got[127].astype(int)-got[7].astype(int)-got[120].astype(int)+got[0].astype(int)
            scores["interaction"]=measure(inter,np.zeros_like(inter))
            tabs["focus"].append([lead,name,key,N,*[int(q) for j in (0,7,120,127) for q in y[j]],
                                  int(inter.sum())])
            tabs["fixed"].append([lead,name,key,N,best,int(vals[best]),fixed,
                                 *y[128+fixed].tolist(),*y[160+fixed].tolist()])
            for b,part in enumerate(PARTS):
                single,omit=1<<b,127-(1<<b)
                tabs["terms"+lead].append([name,key,part,*y[single].tolist(),*y[omit].tolist(),
                                           *[fmt(x) for x in scores["phi"][b]]])
            print(tag,name,key,N,y[[0,7,120,127],0].tolist(),[fmt(v[0]) for v in scores["phi"]],
                  "best",best,int(vals[best]),"fixed",fixed,int(vals[fixed]),int(y[160+fixed,0]),flush=True)
        for h in range(32):
            line=[lead,name,h]
            for item in out.values():
                v=np.array(item["all"])
                rank=int(1+(v[128:160,0]>v[128+h,0]).sum())
                line.extend([rank,int(v[128+h,0]),int(v[160+h,0])])
            tabs["heads"+lead+name].append(line)
    return result

def main(partial):
    result={}
    tabs=defaultdict(list)
    for tag in PROMPTS:
        if partial and not (DATA/f"signals_q4_{tag}.json.gz").exists():continue
        result[tag]=evaluate(tag,tabs,result.get("original"))
    if partial:return
    for key,lines in tabs.items():
        (ROOT.parent/"tables"/("signals_"+key+".tex")).write_text(
            "".join(" & ".join(map(str,row))+r" \\"+"\n" for row in lines))
    (ROOT/"signals.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")

if __name__=="__main__":main("--partial" in sys.argv)

"""Causal access to the E cache after restricting the M20 change."""
from collections import defaultdict
import json,sys
from math import comb
import numpy as np

from after_m20_plan import SOURCES,STATES,SITES,plans
from digit_space_report import (paired,table,count,N,B,D,grid,decode,PROMPTS,DATA,HERE,
                                development,test,REV,DIGEST,train,through_newline)

METHODS=list(plans())
SPECIAL=["key","value","first","later","H0","H4","H6","except_later"]

def read(tag,tab):
    with np.load(DATA/f"after_m20_{tag}.npz") as f:
        m=json.loads(f["meta"].item())
        assert m["revision"]==REV and m["sha256"]==DIGEST and m["tag"]==tag
        assert m["prefix"]==PROMPTS[tag] and m["questions"]==test() and m["rows"]==list(map(list,grid()))
        assert m["train"]==development() and m["train_prefix"]==PROMPTS["original"]
        assert m["sources"]==SOURCES and m["sites"]==SITES and m["methods"]==METHODS
        y,gap,basis,restore=[f[k] for k in ("ids","gap","basis","restore")]
    assert y.shape==(2510,3,28,4) and gap.shape==(*y.shape[:-1],3)
    assert y.min()>=0 and y.max()<151936 and y.dtype==np.int32
    assert gap.min()>=0 and np.isfinite(gap).all()
    with np.load(DATA/f"digit_space_{tag}.npz") as f:
        p=json.loads(f["meta"].item())
        assert p["rows"]==m["rows"]
        space=train(f["train"])[0]["First8"]
        assert np.linalg.norm(basis@basis.T-space@space.T)<.00001
        idx=[p["methods"].index(j) for j in STATES.values()]
        prev=f["swap_ids"][:,p["modes"].index("Edited")][:,idx]
        good=decode(f["class_ids"][:,0])==np.prod(test(),axis=1)
        solved={tuple(row) for row,ok in zip(test(),good,strict=True) if ok}
    assert np.array_equal(restore,prev[:,0]) and np.array_equal(y[:,:,15],prev[:,1:])
    assert (y[:,:,:24,0]==prev[:,1:,None,0]).all() and (y[:,:,24:,0]==prev[:,1:2,None,0]).all()
    assert np.array_equal(y[:,0,[0,2,13,15]],y[:,0,-4:]) and (y[:,:1,24]==y[:,:,24]).all()
    # Equal visible tokens with identical cache choices must give identical outputs.
    for j in range(3):
        mask=prev[:,j+1,0]==restore[:,0]
        assert (y[mask,j,0]==restore[mask]).all()
        mask=prev[:,j+1,0]==prev[:,1,0]
        assert np.array_equal(y[mask,j][:,[0,2,13,15]],y[mask,j,24:])
    active=np.array([(n,b) in solved and (n,d) in solved for n,b,d in grid()])
    target=N*D
    base=N*B
    strict=active&(target//100==base//100)&(target//10%10!=base//10%10)&(target%10!=base%10)
    agree=strict&(restore[:,0]==prev[:,1,0])&(restore[:,0]==15+target//100)
    sets=dict(All=np.ones_like(active),Eligible=active,Strict=strict,Agree=agree)
    tab["checks"].append([tag[0].upper(),*[count(s) for s in sets.values()],
                          count(gap==0),4*len(y),count((y[:,0,0]!=restore).any(1))])
    return y,prev,sets

def shares(t):
    z=t[:16].astype(float)
    vals=[]
    for j in range(4):
        bit=1<<j
        vals.append(sum((z[i+bit]-z[i])/(4*comb(3,i.bit_count())) for i in range(16) if not i&bit))
    assert np.allclose(sum(vals),z[15]-z[0])
    return np.stack(vals)

def stats(tag,tab):
    y,prev,sets=read(tag,tab)
    lead=tag[0].upper()
    z=decode(y)
    full=through_newline(prev[:,1])
    hit=z==(N*D)[:,None,None]
    old=z==(N*B)[:,None,None]
    same=(through_newline(y)==full[:,None,None]).all(3)
    net=decode(prev)==(N*D)[:,None]
    out={}
    for title,mask in sets.items():
        t=out[title]=dict(n=count(mask),refs=net[mask].sum(0).tolist())
        calc=paired(N[mask])
        for i,k in enumerate(SOURCES):
            answers=hit[mask,i]
            scores=np.stack([v[mask,i].sum(0) for v in (hit,old,same)],1)
            report=t[k]=dict(scores=scores.tolist(),shares=shares(scores).tolist(),compare={})
            keep=[0,2,13,15,24,25,26,27]
            tab["focus"+lead].append([title,k,count(mask),t["refs"][0],*scores[keep,0].tolist()])
            for b,name in enumerate(SITES):
                vals=report["shares"][b]
                tab["parts"+lead].append([title,k,name,*[f"{round(z,1) or 0.:.1f}" for z in vals]])
            for a,b in ((27,24),(25,24),(25,26),(27,25),(15,0),(2,0),(2,13),(17,16)):
                values=calc(answers[:,a],answers[:,b])
                report["compare"][METHODS[a]+"-"+METHODS[b]]=values
                if a in (27,25) and title in ("Eligible","Agree"):
                    tab["delta"+lead].append([title,k,METHODS[a][6:],METHODS[b][6:],*values[:2],
                                             *[f"{v:.1f}" for v in values[2:]]])
            if title in ("Eligible","Agree"):
                print(tag,title,tab["focus"+lead][-1],scores[16:24,0].tolist(),flush=True)
    for i,k in enumerate(SOURCES):
        for j,name in enumerate(METHODS):
            label=name.replace("_"," ")
            row=[lead,k,label]
            for title in sets:row.extend(out[title][k]["scores"][j])
            tab["full"+lead+k].append(row)
    return out

def main(partial):
    tab=defaultdict(list)
    out={"sources":SOURCES,"sites":SITES,"methods":METHODS}
    for tag in ("original","new"):
        if partial and not (DATA/f"after_m20_{tag}.npz").exists():continue
        out[tag]=stats(tag,tab)
    if partial:return
    for k,v in tab.items():table("after_m20_"+k,v)
    (HERE/"after_m20_results.json").write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")

if __name__=="__main__":main("--partial" in sys.argv)

"""Reconstruct every comparison of the three terms of the block-zero sum."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from checkpoints import MODELS
from entry_plan import KEYS, MASKS, MODES, NAMES, PROMPTS, SHADOWS, indices
from panel import sample
from scoring import DATA, Scores, load, rank_heads

HERE=Path(__file__).resolve().parent
ROWS=sample("test")
LEFT=np.array(ROWS)[:,0]
LABELS=dict(zip(KEYS,("2.5 / 0.5B","3.5 / 0.8B","3.5 / 4B","3.5 / 9B"),strict=True))
ORDER=tuple(itertools.permutations("IAM"))


def table(tag,rows):
    lines=[" & ".join(map(str,row))+r" \\" for row in rows]
    (HERE.parent/"tables"/("entry_"+tag+".tex")).write_text("\n".join(lines)+"\n")


def read(k,name):
    o=load(k+"_entry_"+name)
    dev=Scores(load(k+"_dev"))
    idx,at=indices()
    site=dev.select()["edge"]
    choice=rank_heads(dev,Scores(load(k+"_heads")))[site]["order"][:2]
    meta=o["meta"]
    assert (o["site"],o["selected"])==(site,choice)
    assert (meta["name"],meta["revision"])==MODELS[k]
    assert meta==dict(dev.o["meta"],prefix=PROMPTS[name])
    assert o["pairs"]==list(map(list,ROWS)) and o["key"]==k
    assert o["names"]==NAMES[:-len(SHADOWS)] and o["masks"]==MASKS
    parts=o["parts"]
    assert len(parts)==(200+o["bs"]-1)//o["bs"]
    assert len({p["groups"] for p in parts})==1
    assert o["heads"]%parts[0]["groups"]==0
    ids=np.concatenate([p["ids"] for p in parts],axis=0)
    assert ids.shape==(200,len(o["names"]),4)
    target=Scores(load(k+"_test"))
    ok=(ids[:,0]==target.base).all(1)&(ids[:,1]==target.goal).all(1)
    out={}
    for mode in MODES:
        assert np.array_equal(ids[:,at[mode][0]],ids[:,0])
        out[mode]=(ids[:,at[mode]]==target.goal[:,None]).all(-1)
    for label in ("all","pair"):
        g=np.concatenate([p["geometry"][label] for p in parts],axis=0)
        assert g.shape==(200,8,2) and np.isfinite(g).all()
        assert np.allclose(g[:,0],0) and np.allclose(g[:,-1],[1,0],rtol=0,atol=1e-6)
        out[label+"_proj"]=g[...,0]
        out[label+"_off"]=g[...,1]
    out["ok"]=ok
    out["block"]=site
    return out


def at(mask):
    return MASKS.index("".join(c for c in "IAM" if c in mask) or "none")


def averages(y):
    delta=np.zeros((len(y),3))
    for order in ORDER:
        for i,c in enumerate(order):
            delta[:,"IAM".index(c)] += y[:,at(order[:i+1])] - y[:,at(order[:i])]
    delta/=6
    assert np.allclose(delta.sum(1),y[:,-1]-y[:,0],atol=1e-6)
    return delta.mean(0)


def compare(q,m,a,b):
    x=q[a][m] if isinstance(a,str) else a[m]
    y=q[b][m] if isinstance(b,str) else b[m]
    labels,which=np.unique(LEFT[m],return_inverse=True)
    diff=np.bincount(which,weights=x.astype(int)-y.astype(int))
    size=np.bincount(which)
    r=np.random.default_rng(121327).integers(len(labels),size=(10000,len(labels)))
    z=np.quantile(diff[r].sum(1)/size[r].sum(1),[.025,.975])
    return [int((x&~y).sum()),int((y&~x).sum()),*[f"{100*u:.1f}" for u in (diff.sum()/size.sum(),*z)]]


def main():
    active=[k for k in KEYS if all((DATA/(k+"_entry_"+p+".json.gz")).is_file() for p in PROMPTS)]
    assert active and ("--partial" in sys.argv or tuple(active)==KEYS)
    data={k:{p:read(k,p) for p in PROMPTS} for k in active}
    good={k:np.logical_and.reduce([q["ok"] for q in d.values()]) for k,d in data.items()}
    joint=np.logical_and.reduce(list(good.values()))
    assert joint.any()
    choices,roles,effect,tests=[],[],[],[]
    out=dict(joint=np.flatnonzero(joint).tolist(),models={})
    for k,d in data.items():
        use=good[k]
        model=out["models"][k]=dict(common=np.flatnonzero(use).tolist())
        for p,q in d.items():
            prompt=p.capitalize()
            label=LABELS[k]
            result=model[p]={}
            for z,m in [("All",np.ones(200,dtype=bool)),("Clean",q["ok"]),("Both",use),("Joint",joint)]:
                counts={mode:q[mode][m].sum(0).tolist() for mode in MODES}
                result[z]=dict(n=int(m.sum()),**counts)
                choices.append([label,prompt,z,int(m.sum()),*counts["all"]])
            coeff={mode:averages(q[mode][use].astype(float)).tolist() for mode in ("all","supply","pair","all_proj","pair_proj")}
            result["coeff"]=coeff
            effect.append([label,prompt,int(use.sum()),*[f"{value*100:.1f}" for row in coeff.values() for value in row]])
            print(k,p,int(use.sum()),"mix",result["Both"]["all"],"pair",result["Both"]["pair"],"stop",result["Both"]["restore"],flush=True)
            result["geometry"]={}
            for i,m in enumerate(MASKS):
                if m=="none":continue
                values=[q[j][use,i].mean() for j in ("all_proj","all_off","pair_proj","pair_off")]
                result["geometry"][m]=list(map(float,values))
                roles.append([label,prompt,m,*[result["Both"][j][i] for j in MODES],*[f"{v:.3f}" for v in values]])
            for u,v in [("I","AM"),("AM","A"),("AM","M")]:
                a,b=q["all"][:,at(u)],q["all"][:,at(v)]
                tests.append([label,prompt,u,v,int(use.sum()),*compare(q,use,a,b)])
            for u,v in [("pair","restore"),("supply","stop")]:
                a,b=q[u][:,-1],q[v][:,-1]
                tests.append([label,prompt,u.capitalize(),v.capitalize(),int(use.sum()),*compare(q,use,a,b)])
    for tag,rows in [("choices",choices),("roles",roles),("effect",effect),("tests",tests)]:
        table(tag,rows)
    (HERE/"entry.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()

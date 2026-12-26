"""Check H8's exact interaction and score paired, complete greedy outputs."""
import gzip
import json
import sys

import numpy as np

from competition_plan import HERE,LAYOUTS,METRICS,MODES,NAMES,PAIRS,REFERENCES,ROLES,SCOPES
from checkpoints import MODELS
from panel import directions


def table(name,rows):
    lines=[" & ".join(map(str,row))+r" \\" for row in rows]
    (HERE.parent/"tables"/("competition_"+name+".tex")).write_text("\n".join(lines)+"\n")


def uncertainty(left):
    ids,ix=np.unique(left,return_inverse=True)
    idx=np.random.default_rng(81192).integers(len(ids),size=(10000,len(ids)))
    den=np.bincount(ix)[idx].sum(1)
    def gap(x,y):
        delta=x.astype(float)-y.astype(float)
        d=np.bincount(ix,weights=delta)[idx].sum(1)
        lo,hi=np.percentile(100*d/den,[2.5,97.5])
        return [int((x&~y).sum()),int((y&~x).sum()),*[f"{v:.1f}"for v in (delta.mean()*100,lo,hi)]]
    return gap


def data(key):
    raw=json.loads(gzip.decompress((HERE/"data"/f"competition_{key}.json.gz").read_bytes()))
    assert (raw["meta"]["model"],raw["meta"]["revision"])==MODELS["q25"]
    assert raw["names"]==NAMES and raw["metrics"]==METRICS
    assert raw["prefix"]==LAYOUTS[key] and raw["layout"]==key
    for name,expected in (("modes",MODES),("references",REFERENCES)):
        assert raw[name]=={k:list(v) for k,v in expected.items()}
    rows=PAIRS[key]()
    assert raw["rows"]==rows
    n,b,m,d=np.asarray(rows).T
    ids=np.concatenate([p["ids"] for p in raw["parts"]])
    assert ids.shape==(len(rows),len(NAMES),4) and ((ids>=0)&(ids<151936)).all()
    assert np.array_equal(ids[:,0],ids[:,4])
    targets=np.stack([n*b,m*b,n*d,m*d],1)
    assert (targets>=100).all() and (targets<1000).all()
    digits=np.stack([(targets//j%10)+15 for j in (100,10,1)]+[np.full_like(targets,198)],-1)
    assert (np.diff(np.sort(digits[:,:,:3],axis=1),axis=1)>0).all()
    ok=(ids[:,:4]==digits).all((1,2))
    hit={k:(ids[:,i,None,:]==digits).all(-1)for i,k in enumerate(NAMES)}
    first={k:(ids[:,i,0]==digits[:,3,0])for i,k in enumerate(NAMES)}
    a=np.concatenate([p["aux"]for p in raw["parts"]])
    assert a.shape==(len(rows),2,4,len(METRICS)) and np.isfinite(a).all()
    aux={name:a[...,i]for i,name in enumerate(METRICS)}
    assert np.max(np.abs(aux["mass_total"]-1-aux["mass_right"]-aux["mass_left"]))<1e-9
    assert aux["mass_total"].min()>0
    assert aux["error"].max()<1e-4 and aux["value_error"].max()<1e-4
    return rows,ids,hit,first,ok,aux


def main():
    seen=set()
    roles,checks,single,effects,geometry,via=[],[],[],[],[],[]
    summary={}
    for k in LAYOUTS:
        if "--partial" in sys.argv and not (HERE/"data"/f"competition_{k}.json.gz").is_file():continue
        rows,ids,hit,first,ok,aux=data(k)
        for n,b,m,d in rows:
            key=(tuple(sorted((n,m))),tuple(sorted((b,d))))
            assert key not in seen
            seen.add(key)
        left=np.array(rows)[:,0]
        gap=uncertainty(left[ok])
        tag=k.capitalize()
        s=summary[k]=dict(n=int(ok.sum()),eligible=np.flatnonzero(ok).tolist(),arms={},measurements={})
        checks.append([tag,len(rows),int(ok.sum()),len(set(left[ok])),
                       *[int(hit[j][:,i].sum())for i,j in enumerate(NAMES[:4])],
                       f"{aux['error'].max():.2g}",f"{aux['value_error'].max():.2g}",
                       f"{np.sqrt(aux['kernel'].sum()/aux['kernel_size'].sum()):.4f}"])
        for label,z in hit.items():
            s["arms"][label]=dict(raw=z.sum(0).tolist(),clean=z[ok].sum(0).tolist(),
                                   first=int((first[label]&ok).sum()))
        print(k,ok.sum(),"max",aux['error'].max(),aux['value_error'].max())
        single.append([tag,int(ok.sum()),*[int(hit[name][ok,column].sum()) for name,column in
            (("left4",1),("left8",1),("right4",2),("right8",2),("v78",2),("four_TUR",3),("eight",3),("all_TUR",3))],
            *[int((ok&hit[a][:,1]&hit[b][:,2]&hit[c][:,3]).sum()) for a,b,c in
             (("left4","right4","four_none"),("left8","right8","four_TUR"))]])
        for j,scope in enumerate(SCOPES):
            display="Four" if not j else "Rest"
            def name(q,scope=scope):return scope+"_"+q
            def y(q,scope=scope):return hit[scope+"_"+q][ok,3]
            def output(q):return ids[ok,NAMES.index(name(q))]
            for r in ROLES:
                arm=s["arms"][name(r)]
                ref=(output("TUR")==output(r)).all(-1)
                roles.append([tag,display,r.capitalize() if r.islower() else r,
                              int(ok.sum()),arm["first"],*arm["clean"],arm["raw"][3],int(ref.sum())])
            contrasts=[("TUR","none"),("TUR","TU"),("TUR","R"),("R","none"),
                       ("TU","none"),("TUR","add"),("TUR","V"),("TUR","restore_none"),
                       ("give_none","none"),("TUR","restore_add")]
            s[scope]={}
            for a,b in contrasts:
                result=gap(y(a),y(b))
                s[scope][a+"-"+b]=result
                effects.append([tag,display,a.replace("_"," "),b.replace("_"," "),*result])
            counts=[int(y(q).sum())for q in
                    ("none","TU","R","TUR","add","double","V","K","restore_none","give_none","restore_add","give_add")]
            via.append([tag,display,*counts])
            print(display,counts,"vs additive",gap(y("TUR"),y("add")))
            for i,pos in enumerate(("E","H","Tens","Units")):
                def avg(q,i=i,j=j):return float(aux[q][:,j,i].mean())
                ratio=np.sqrt(avg("mixed")/avg("joint"))
                proj=np.sqrt(avg("out_mixed")/avg("out_joint"))
                fields=[np.sqrt(avg("out_"+v)) for v in ("left","right","joint","mixed")]
                values=[avg("mass_left"),avg("mass_right"),*fields,ratio,proj]
                geometry.append([tag,display,pos,*[f"{v:.4f}" for v in values]])
                s["measurements"][display+"_"+pos]=values
        print(single[-1])
    if "--partial" not in sys.argv:
        assert len(seen)==len(directions())//4==1118
    for key,rows in [("checks",checks),("roles",roles),("single",single),("effects",effects),("via",via),("geometry",geometry)]:
        table(key,rows)
    (HERE/"competition_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()

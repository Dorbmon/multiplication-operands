"""One frozen M20 subspace across two demonstration sets and two trajectories."""
from collections import defaultdict
import json,sys
import numpy as np
from common_report import N,B,D,grid
from chain_report import table,count
from neutral_report import decode,through_newline
from factorizations_report import paired
from cutset import PROMPTS
from settings import development,test,HERE,DATA
from upper_cpu import REV,DIGEST
from digit_space_plan import train,first,BASES,MODES,METHODS,VARIANTS,SCALES
from factorizations_plan import categories

def overlap(x,tab):
    """Exploratory check motivated by the proximity of control outcomes."""
    spaces,_=train(x)
    n,b=np.array(development()).T
    a=n//10
    z=np.column_stack((categories(n),categories(10*(n%10)+b)))
    def adjusted(label):
        t=categories(label)
        y=t-z@np.linalg.lstsq(z,t,rcond=1.e-10)[0]
        return y,np.linalg.matrix_rank(y,tol=1.e-9)
    product,r=adjusted(a*b)
    free,s=adjusted(10*a+b)
    assert (r,s)==(15,16)
    assert np.max(abs(product-free@np.linalg.lstsq(free,product,rcond=1.e-10)[0]))<1.e-10
    values={}
    for k,v in spaces.items():
        if v.shape[1]!=8:continue
        vals=[float((np.linalg.norm(v.T@spaces[t])**2)/8) for t in
              ("First8","High","Tens","Interaction","Raw")]
        values[k]=vals
        tab["overlap"].append([k,*[f"{x:.4f}" for x in vals]])
    return values

def read(tag,keep,tab):
    with np.load(DATA/f"digit_space_{tag}.npz") as f:
        meta=json.loads(f["meta"].item())
        x=f["train"]
        assert meta["revision"]==REV and meta["sha256"]==DIGEST and meta["tag"]==tag
        assert meta["prefix"]==PROMPTS[tag] and meta["questions"]==test()
        shown={tuple(map(int,line.split("=")[0].split("*"))) for line in PROMPTS[tag].splitlines()}
        assert not shown.intersection(map(tuple,test()))
        assert len(shown.intersection(map(tuple,development())))=={"original":0,"new":3}[tag]
        assert meta["rows"]==list(map(list,grid())) and meta["train"]==development()
        assert meta["train_prefix"]==PROMPTS["original"] and meta["modes"]==MODES
        assert meta["methods"]==METHODS and meta["bases"]==BASES and meta["scales"]==SCALES
        if keep is not None:assert np.array_equal(x,keep)
        q,w=train(x)
        c,s,g,h,v,t=[f[k] for k in ("class_ids","swap_ids","class_gap","swap_gap","swap_change","swap_norm")]
    assert c.shape==g.shape==(539,37,4) and s.shape==h.shape==(2510,2,70,4)
    assert all(z.dtype==np.int32 and z.min()>=0 and z.max()<151936 for z in (c,s))
    assert all(np.isfinite(z).all() and z.min()>=0 for z in (g,h,t))
    assert v.shape==(2510,896) and t.shape==(2510,1+2*len(q))
    v=v.astype("f8")
    lengths=[np.linalg.norm(v,axis=1)]
    for mat in q.values():
        part=v@mat@mat.T
        lengths.extend([np.linalg.norm(part,axis=1),np.linalg.norm(v-part,axis=1)])
    sizes=np.stack(lengths,1)
    worst=float(abs(sizes-t).max())
    assert np.allclose(sizes,t,rtol=1.e-5,atol=1.e-5),worst
    fraction=(sizes[:,1::2]/sizes[:,:1])**2
    assert np.min(np.diff(fraction[:,:8],axis=1))>=-1.e-10
    assert np.max(abs(fraction+(sizes[:,2::2]/sizes[:,:1])**2-1))<1.e-10
    with np.load(DATA/f"common_{tag}.npz") as f:
        p=json.loads(f["meta"].item())
        ordinary=f["ordinary_ids"][:,p["ordinary"].index("base")]
        swaps=f["swap_ids"][:,[p["swap"].index(a) for a in ("base","78")]]
    assert np.array_equal(c[:,0],ordinary)
    assert np.array_equal(s[:,[0,1],[0,1]],swaps)
    tab["check"].append([tag[0].upper(),meta["batch"],len(x),w.shape[0],count(g==0),
                         count(h==0),2*len(s)+len(c),f"{worst:.2g}"])
    return x,c,s,fraction

def specify(tag,c,tab,out):
    a=tag[0].upper()
    n,b=np.array(test()).T
    baseline=c[:,0]
    ordinary=decode(baseline)
    old=baseline[:,0]-15
    assert (old>=1).all() and (old<=9).all()
    products=n[:,None,None]*np.arange(1,10)[None,None,:]
    label=np.arange(1,10)
    allowed=(first(products)==label[None,:,None]).any(2)
    change=label!=old[:,None]
    clean=ordinary==n*b
    data=c[:,1:].reshape(539,4,9,4)
    assert (data[np.arange(539),:,old-1]==baseline[:,None]).all()
    for j,k in enumerate(SCALES):
        y=data[:,j]
        hit=y[:,:,0]==label+15
        dec=decode(y)
        suffix=(through_newline(y)[:,:,1:]==through_newline(baseline)[:,None,1:]).all(-1)&(dec!=-1)
        same=(dec==ordinary[:,None])&(dec!=-1)
        anyprod=(dec[:,:,None]==products).any(-1)
        assert not (hit&same&change).any()
        assert not (hit&~allowed&anyprod).any()
        for title,gate in [("All",change),("Clean",change&clean[:,None])]:
            # For each target, try the exact same vector menu with the
            # other seven destinations. Keep the original class fixed.
            yfirst=y[:,:,0]-15
            different=(yfirst[:,:,None]==label[None,None,:])&change[:,:,None]
            different&=~np.eye(9,dtype=bool)[None]
            any_other=different.sum(1)
            assert (any_other+hit)[change].max()<=8
            # Summing across the eight designations counts every change
            # to another nonzero digit once, even with duplicate outputs.
            assert int(((any_other+hit)*gate).sum())==count((yfirst>=1)&(yfirst<=9)&(yfirst!=old[:,None])&gate)
            for name,mask in [("Every",gate),("Possible",gate&allowed),("Impossible",gate&~allowed)]:
                line=[count(mask),*[count(mask&v) for v in (hit,hit&suffix,same,anyprod,hit&anyprod)]]
                out["classes"][str(k)+" "+title+" "+name]=line
                tab["classes"].append([a,title,name,f"{k:g}",*line])
                if title=="Clean":
                    total=int(any_other[mask].sum())
                    shuffled=total/7
                    delta=hit[mask].astype(float)-any_other[mask]/7
                    ix=np.broadcast_to(n[:,None],mask.shape)[mask]
                    keys,group=np.unique(ix,return_inverse=True)
                    draws=np.random.default_rng(97021).multinomial(len(keys),[1/len(keys)]*len(keys),size=10000)
                    boot=(draws@np.bincount(group,weights=delta))/(draws@np.bincount(group))
                    vals=[float(100*z) for z in (delta.mean(),*np.quantile(boot,[.025,.975]))]
                    tab["designation"].append([a,name,f"{k:g}",*line[:2],total,f"{shuffled:.1f}",
                                               *[f"{v:.1f}" for v in vals]])
                    out["relabel"][str(k)+" "+name]=[total,shuffled,*vals]
                if k==1 and title=="Clean":print(tag,title,name,line,flush=True)

def report(tag,data,tab):
    x,c,s,fraction=data
    out={"classes":{},"scores":{},"paired":{},"fraction":{},"relabel":{}}
    lead=tag[0].upper()
    specify(tag,c,tab,out)
    intact=set(tuple(row) for row,v in zip(test(),decode(c[:,0]),strict=True) if v==np.prod(row))
    active=np.array([(n,b) in intact and (n,d) in intact for n,b,d in grid()])
    diff=N*B//100!=N*D//100
    take=active&diff
    assert take.any()
    measures={"All":np.ones_like(active),"Eligible":active,"Different":take,"Same":active&~diff}
    for i,name in enumerate(BASES):
        record=out["fraction"][name]={}
        row=[lead,name]
        for k,mask in measures.items():
            a=fraction[mask,i]
            record[k]=[float(a.mean()),float(np.median(a))]
            row.extend([f"{v:.4f}" for v in record[k]])
        tab["length"].append(row)
    for i,mode in enumerate(MODES):
        z=s[:,i].swapaxes(0,1)
        result=decode(z)
        exact=result==N*D
        firsthit=z[:,:,0]==15+N*D//100
        old=result==N*B
        assert (exact<=firsthit).all() and not np.any(exact&old)
        for k,mask in measures.items():
            totals=np.column_stack([(w&mask).sum(-1) for w in (firsthit,exact,old)])
            out["scores"][mode+" "+k]=dict(n=count(mask),counts=dict(zip(METHODS,totals.tolist(),strict=True)))
        for j,name in enumerate(METHODS):
            nums=name.split() if j>=2 else [name,"--"]
            row=[lead,*nums]
            for k in measures:row+=out["scores"][mode+" "+k]["counts"][name]
            rule=nums[1] in ("Length","Other")
            tab["scores"+lead+mode+("Match" if rule else "")].append(row)
        def col(name):return METHODS.index(name)
        pairs=[("Part","Rest"),("Part","Original"),("Changed","Part"),
               ("Length","Other"),("Length","Changed")]
        def full(k):return "First8 "+k if k in VARIANTS else k
        trials=[(full(q),full(p)) for q,p in pairs]
        trials+=[("First8 Part",key+" Part") for key in ["High","Tens","Interaction","Raw"]]
        for k,metric,mask in [("First",firsthit,take),("Exact",exact,active)]:
            compare=paired(N[mask])
            for a,b in trials:
                stats=compare(metric[col(a),mask],metric[col(b),mask])
                out["paired"][mode+" "+k+" "+a+" vs "+b]=stats
                tab["delta"+lead].append([mode,k,count(mask),a,b,*stats[:2],*[f"{x:.1f}" for x in stats[2:]]])
        for k in ("Eligible","Different","Same"):
            rec=out["scores"][mode+" "+k]
            tab["focus"].append([lead,mode,k,rec["n"],*[v for key in ("Original","Changed","First8 Part","First8 Rest")
                                                     for v in rec["counts"][key][:2]]])
        print(tag,mode,"eligible",count(active),"different",count(take),flush=True)
        for k in ["Original","Changed","First8 Part","First8 Rest","First8 Length","First8 Other",
                  "High Part","Interaction Part","Raw Part"]:
            print(k,*[out["scores"][mode+" "+name]["counts"][k][:2] for name in ("Eligible","Different")],flush=True)
    return out

def main(partial):
    tab=defaultdict(list)
    result={"names":METHODS,"modes":MODES,"bases":BASES}
    keep=None
    for tag in ("original","new"):
        if partial and not (DATA/f"digit_space_{tag}.npz").exists():continue
        data=read(tag,keep,tab)
        keep=data[0]
        result[tag]=report(tag,data,tab)
    if keep is not None:result["overlap"]=overlap(keep,tab)
    if partial:return
    for k,v in tab.items():table("digit_space_"+k,v)
    (HERE/"digit_space_results.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")

if __name__=="__main__":main("--partial" in sys.argv)

"""Cross-factorization reconstruction and paired causal comparisons, CPU only."""
from collections import defaultdict
import json,sys
import numpy as np
from factorizations_plan import (build,verify,STAGES,ACTIVE,NAMES,QUESTIONS,interpolate)
from chain_report import table,count
from cutset import PROMPTS
from neutral_report import decode,through_newline
from replay_cutset import digest
from settings import DATA,HERE,snapshot,DEMO,test
from upper_cpu import REV,DIGEST

OPTIONS=["Ordinary","Add","Product","Other nine","Sum","Powers"]

def answer_only(plan,tab):
    """Codes produced by looking up the final answer with no intermediate state."""
    where,groups,labels,legal,c,perms=plan
    answers=np.prod(QUESTIONS,axis=1)
    first=np.array([int(str(y)[0]) for y in answers])
    out={}
    for label,t in [("Integer",answers),("Tens up",answers//10),
                    ("Leading",first),("Exact",answers)]:
        numbers=label in ("Integer","Tens up")
        z=t[:,None] if numbers else (t[:,None]==np.unique(t)).astype(float)
        scores=interpolate(z.reshape(81,10,-1),c)
        if numbers:
            ok=np.abs(scores-scores[:1])[:,:,0]<.5-1.e-9
            assert np.max(np.abs(scores[2:4]-scores[:1]))<1.e-8
        else:
            target=scores[:1].astype(bool)
            best=(scores*target).sum(-1)
            rival=np.where(target,-np.inf,scores).max(-1)
            ok=best>rival+1.e-9
        hits=ok.sum(1)
        assert hits[0]==320
        tab["answer"].append([label,*hits[:6].tolist(),int(hits[6:].min()),
                              f"{hits[6:].mean():.1f}",int(hits[6:].max())])
        out[label]=hits.tolist()
    return out

def check_error(grams,err,coef):
    assert grams.shape==(48,2,81,81) and err.shape==(48,len(coef),32)
    assert np.isfinite(grams).all() and np.isfinite(err).all()
    assert np.max(np.abs(grams-grams.swapaxes(-2,-1)))<1.e-8
    assert np.linalg.eigvalsh(grams).min()>-1.e-7
    # Reconstruct errors directly from Gram matrices, without activations.
    # The across-u mean and zero-mean variations are orthogonal. The
    # other-nine prediction subtracts one ninth of the current deviation.
    mean=coef-coef[0]
    unit=np.repeat(mean[1:2],len(mean),axis=0)
    unit[0]=0
    unit[3]-=(coef[2]-coef[1])/9
    def quadratic(y,x):
        return np.einsum("ijk,ijk->ij",y@x,y)
    direct=np.stack([quadratic(mean,m)+quadratic(unit,u) for m,u in grams])
    assert np.allclose(err,direct,rtol=1.e-7,atol=1.e-8),np.abs(err-direct).max()
    return float(np.abs(err-direct).max())

def paired(index):
    keys,ix=np.unique(index,return_inverse=True)
    w=np.random.default_rng(17763).multinomial(len(keys),np.ones(len(keys))/len(keys),size=10000)
    b=w@np.bincount(ix)
    def compare(x,y):
        delta=x.astype(int)-y.astype(int)
        stats=(w@np.bincount(ix,weights=delta))/b
        return [count(delta>0),count(delta<0),*[float(v)*100 for v in [delta.mean(),*np.quantile(stats,[.025,.975])]]]
    return compare

def summarize(tag,plan,tab):
    lead=tag[0].upper()
    where,groups,labels,legal,c,perms=plan
    assert legal.all()
    ids=(10*where[:,None]+np.arange(10)).ravel()
    rows=np.asarray(QUESTIONS)[ids]
    expected=np.prod(rows,axis=1)
    target=np.array([int(str(v)[0])+15 for v in expected])
    groups=np.repeat(groups,10)
    left,right=rows.T
    demos=np.array([tuple(row) in DEMO[tag] for row in rows])
    assert len(set(map(tuple,rows)))==320
    assert sum(demos)==(1 if tag=="original" else 2)
    with np.load(DATA/f"factorizations_{tag}.npz") as f:
        info=json.loads(f["meta"].item())
        assert info["revision"]==REV and info["sha256"]==DIGEST
        assert info["prefix"]==PROMPTS[tag] and info["tag"]==tag
        assert info["questions"]==QUESTIONS and info["ids"]==ids.tolist()
        assert info["stages"]==STAGES and info["active"]==ACTIVE and info["methods"]==NAMES
        assert info["permutations"] == perms
        # Different LAPACK kernels retain different roundoff near zero in
        # the pseudoinverse. Keep the archived fingerprint and permit the
        # independently checked OpenBLAS Haswell build. Both must pass
        # the full Gram-matrix reconstruction in check_error below.
        if info["coefficients"] != digest(c):
            assert info["coefficients"] == "2554acfe8ab0f9af547d05614cbd7a4d066562b23797cb5f152dd3febbb9a87a"
            assert digest(c) == "110dfcc7918da805f51781a9de1a0e1d609283388a5189a63135c511ed0476cb"
        err,gram,seq,gap=[f[k] for k in ("err","gram","ids","gap")]
    assert seq.shape==gap.shape==(16,len(NAMES),320,4)
    assert seq.min()>=0 and seq.max()<151936 and seq.dtype==np.int32
    assert gap.min()>=0 and np.isfinite(gap).all()
    worst=check_error(gram,err,c)
    cpu=snapshot("factorizations_cpu")
    assert cpu["revision"]==REV and cpu["sha256"]==DIGEST and cpu["samples"]==list(range(0,320,17))
    comparisons=[]
    for site in ("M20","S20"):
        for label in ("ordinary","product"):
            chk=cpu["results"][tag][site+"_"+label]
            a=seq[ACTIVE.index(site),NAMES.index(label),cpu["samples"]]
            b=np.array(chk["ids"])
            assert a.shape==b.shape
            comparisons.append(count((a!=b).any(1)))
    expected_indices={tuple(row):i for i,row in enumerate(test())}
    mutual=[(j,expected_indices[tuple(row)])for j,row in enumerate(rows) if tuple(row) in expected_indices]
    j,k=np.array(mutual).T
    with np.load(DATA/f"common_{tag}.npz") as obs:
        orig=obs["ordinary_ids"][:,0]
        differs=count((seq[0,0,j]!=orig[k]).any(1))
    mismatch=count((seq[:,0]!=seq[0,0]).any(-1))
    tab["checks"].append([lead,len(j),differs,mismatch,count(gap==0),*comparisons,f"{worst:.2g}"])
    y=decode(seq)==expected
    first=seq[:,:,:,0]==target
    equal=(through_newline(seq)==through_newline(seq[:,:1])).all(-1)
    assert (y<=first).all()
    out=dict(rows=rows.tolist(),demos=np.flatnonzero(demos).tolist(),error={},accuracy={},comparisons={})
    for i,stage in enumerate(STAGES):
        sums=err[i].sum(-1)
        assert sums[0]==0 and sums[1]>0
        rel=sums/sums[1]
        out["error"][stage]=rel.tolist()
        tab["error"].append([lead,stage,f"{sums[1]/32:.4g}",
             *[f"{z:.3f}" for z in [*rel[2:6],rel[6:].min(),rel[6:].mean(),rel[6:].max()]]])
        if stage in ("M20","S20"):
            for g,(a,b) in enumerate(labels):
                ii=groups[::10]==g
                p=err[i,:,ii].sum(0)
                assert len(p)==len(NAMES)
                stat=p/p[1]
                kept=groups==g
                h=y[ACTIVE.index(stage)][:,kept].sum(-1)
                tab["pairs"].append([lead,stage,a,b,a*b,count(kept),*[f"{z:.2f}" for z in
                    [*stat[2:6],stat[6:].mean()]],*h[:6].tolist(),f"{h[6:].mean():.1f}"])
    return scores(tag,tab,out,groups,demos,expected,first,y,equal)

def scores(tag,tab,out,groups,demos,expected,first,y,equal):
    lead=tag[0].upper()
    compare=paired(groups)
    def describe(h):
        return [*h[:6].tolist(),int(h[6:].min()),f"{h[6:].mean():.1f}",int(h[6:].max())]
    for j,stage in enumerate(ACTIVE):
        ok=y[j,0]
        masks={"All":np.ones(320,bool),"Clean":ok,"Long":expected>=100,"Omit":~demos}
        z=out["accuracy"][stage]={}
        for name,mask in masks.items():
            z[name]={"n":int(mask.sum())}
            for measure,values in (("First",first[j]),("Exact",y[j]),("Same",equal[j])):
                totals=(values&mask).sum(1)
                z[name][measure]=totals.tolist()
                if name=="All" or stage in ("M20","S20"):
                    tab["score" if name=="All" else "focus"].append([lead,stage,name,measure,count(mask),*describe(totals)])
        for m,values in (("First",first[j]),("Exact",y[j])):
            pair=out["comparisons"][stage+" "+m]={}
            for a,b in ((2,1),(2,3),(2,4),(2,5)):
                stats=pair[NAMES[a]+"-"+NAMES[b]]=compare(values[a],values[b])
                if (a,b)==(2,1) or stage in ("M20","S20"):
                    tab["delta"].append([lead,stage,m,OPTIONS[b],*stats[:2],*[f"{x:.1f}" for x in stats[2:]]])
        if stage in ("M20","S20"):
            print(tag,stage,'error',[round(x,3) for x in out['error'][stage][:6]],flush=True)
            for h in [first[j],y[j],equal[j]]:print(describe(h.sum(1)),flush=True)
            print("delta",out["comparisons"][stage+" Exact"]["product-add"],flush=True)
    return out

def main(partial):
    plan=build()
    controls=verify(plan)
    out={"checks":controls,"pairs":plan[2]}
    tab=defaultdict(list)
    out["answer_only"]=answer_only(plan,tab)
    for tag in ("original","new"):
        if partial and not (DATA/f"factorizations_{tag}.npz").exists():continue
        out[tag]=summarize(tag,plan,tab)
    if partial:return
    for k,records in tab.items():
        if k=="error":
            for h in ("M","S"):table("factors_"+k+h,[r for r in records if r[1][0]==h])
        elif k in ("score","delta","focus","pairs"):
            for letter in "ON":
                lines=[r for r in records if r[0]==letter]
                table("factors_"+k+letter,lines)
        else:table("factors_"+k,records)
    (HERE/"factorizations_results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main("--partial" in sys.argv)

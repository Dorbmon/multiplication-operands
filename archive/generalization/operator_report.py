"""Regenerate the operator projections from the recorded bfloat16 vectors."""
import base64
import gzip
import json
import sys

import numpy as np

from operator_plan import (ARMS, BASE, DATA, LEVELS, PREFIX, ROOT, bank,
                           calibration, cases, prompts)
from checkpoints import MODELS

TREAT = ["literal","delta","line","rest","fixed","reverse","nuisance"]


def unpack(blob):
    f = np.frombuffer(base64.b64decode(blob["bits"],validate=True),dtype="<u2")
    v = (f.astype("<u4")<<16).view("<f4").astype("f8").reshape(blob["shape"])
    assert np.isfinite(v).all()
    return v


def length(x):
    return np.linalg.norm(x,axis=-1,keepdims=True)


def normed(x):
    return x/np.maximum(length(x),1.e-16)


def axis(obj):
    values = unpack(obj["states"])
    assert obj["calibration"]==calibration()
    assert values.shape[:2]==(len(obj["results"]),118)
    assert np.all(values[0]==values[0,0])
    q = np.array(calibration())[:,0]
    d = values[:,1::2]-values[:,::2]
    u = np.mean([d[:,q==v].mean(1)for v in sorted(set(q))],axis=0)
    assert np.allclose(u,obj["axis"],rtol=2.e-5,atol=3.e-6)
    assert np.all(u[0]==0) and np.all(length(u[1:])>0)
    return u


def verify(x,y,u):
    steps = dict(zip(ARMS,y,strict=True))
    assert x.shape[0]==len(BASE) and y.shape[1:]==x[:2].shape
    assert np.array_equal(steps["identity"],x[:2]) and np.array_equal(steps["literal"],x[:2][::-1])
    for i,name in enumerate(BASE[2:]):
        assert np.all(steps[name]==x[2+i])
    w = ((x[3]-x[2])+(x[5]-x[4]))/2
    nuisance = normed((x[2]-x[4])+(x[3]-x[5]))*length(w)
    proj = (w*normed(u)).sum(-1,keepdims=True)*normed(u)
    rest = w-proj
    assert np.allclose((proj*rest).sum(-1),0,atol=1.e-9)
    for k,v in dict(delta=w,reverse=-w,nuisance=nuisance,fixed=u,line=proj,
                    rest=rest,rebuilt=proj+rest).items():
        expected = x[:2]+np.array([1.,-1.])[:,None,None]*v
        # Half a bfloat16 ULP, with room for the float32 reductions.
        err = np.abs(steps[k]-expected)
        assert np.all(err<=.004*np.abs(expected)+2.e-5*(1+np.max(abs(v)))),(k,float(err.max()))
    assert np.allclose(length(w),length(nuisance))
    cos = (normed(w)*normed(u)).sum(-1)
    nt = (length(w)**2).sum()
    return dict(norm=float(length(u)[0]),avg=float(length(w).mean()),cos=float(cos.mean()),
                lo=float(cos.min()),hi=float(cos.max()),positive=int((cos>0).sum()),
                energy=float((length(proj)**2).sum()/nt) if nt>0 else 0.,
                mismatch=int(np.any(steps["delta"]!=steps["rebuilt"],axis=-1).sum()))


def analyze(key):
    obj = json.loads(gzip.decompress((DATA/("operator_"+key+".json.gz")).read_bytes()))
    assert obj["key"]==key and obj["rows"]==cases() and obj["base"]==BASE and obj["arms"]==ARMS
    assert list(map(int,obj["results"]))==LEVELS[key]
    meta = obj["meta"]
    if key=="q35s":
        assert obj["suffix"]==dict(width=2,fill=meta["nl"][0],verify=True)
    assert (meta["name"],meta["revision"])==MODELS[key] and meta["prefix"]==PREFIX
    lut = np.array(meta["digits"]+meta["nl"])
    assert len(lut)==11
    tok = np.concatenate([np.array(obj["examples"]),np.array(obj["tokens"]).reshape(144*6,-1)])
    words = bank()+[s for row in cases()for s in prompts(row)]
    assert len(words)==len(tok) and (tok[:,:-7]==tok[0,:-7]).all()
    for z,s in zip(tok,words,strict=True):
        assert np.array_equal(z[[-6,-4,-2]],lut[[int(s[j]) for j in (1,3,6)]])
    for ch in ["*","+"]:
        assert len(set(t[-5]for t,s in zip(tok,words)if s[2]==ch))==1
    assert len(set(tok[:,-5]))==2 and all(len(set(tok[:,i]))==1 for i in [-7,-3,-1])
    u = axis(obj)
    a,b,c,x,y,e,f,h,j,k,r,s,g = np.array(cases()).T
    targets = np.stack([a*b+c,a+b+c,x*y+h,e+f+h,j*k+g,r+s+g])
    assert np.array_equal(targets[[2,4]],targets[[3,5]])
    assert (targets[2]!=targets[4]).all() and (x*y!=j*k).all() and np.all((targets>=10)&(targets<100))
    truth = lut[np.stack([targets//10,targets%10,np.full_like(targets,10)],axis=-1)]
    assert (truth[0,:,:2]!=truth[1,:,:2]).all()
    assert not np.any(truth[2:,None,:,:2]==truth[None,:2,:,:2])
    result = dict(geometry={},panels={})
    n = len(cases())
    for idx,(name,parts) in enumerate(obj["results"].items()):
        ids,z = [np.concatenate([part[q]for part in parts],axis=1) for q in ["ids","scores"]]
        assert ids.shape==(32,n,3) and z.shape==ids.shape+(11,) and np.isfinite(z).all()
        known = np.isin(ids,lut)
        assert np.array_equal(ids[known],lut[z.argmax(-1)][known])
        x0,x1 = [np.concatenate([unpack(part[q])for part in parts],axis=dim)
                 for q,dim in [("inputs",1),("responses",2)]]
        assert x0.shape==(6,n,u.shape[-1])
        result["geometry"][name] = geom = verify(x0,x1,u[idx])
        if not idx:
            original = (ids[:6],z[:6])
            clean = (ids[:6]==truth).all(-1)
            result["controls"] = clean.sum(1).tolist()
        for v,orig in zip([ids,z],original,strict=True):
            assert np.array_equal(v[:6],orig)
            assert np.array_equal(v[6:8],v[:2])
            if not idx:
                assert (v[6:].reshape(len(ARMS),2,*v.shape[1:])==orig[None,:2]).all()
        branches = dict(zip(ARMS,ids[6:].reshape(len(ARMS),2,n,3),strict=True))
        geom["outputs"] = int(np.any(branches["delta"]!=branches["rebuilt"],axis=-1).sum())
        geom["max_logit"] = float(np.abs(z[6+2*ARMS.index("delta"):8+2*ARMS.index("delta")]
                                      -z[6+2*ARMS.index("rebuilt"):8+2*ARMS.index("rebuilt")]).max())
        switched = {arm:(v==truth[:2][::-1]).all(-1)for arm,v in branches.items()}
        kept = {arm:(v==truth[:2]).all(-1)for arm,v in branches.items()}
        assert not np.any(kept["identity"]!=clean[:2])
        geom["joint"] = int(np.sum(switched["delta"].all(0)!=switched["rebuilt"].all(0)))
        toggled = [np.stack([switched["s"+i][0],switched["m"+i][1]]) for i in ("1","2")]
        stable = [np.stack([kept["m"+i][0],kept["s"+i][1]]) for i in ("1","2")]
        flags = dict(both=np.logical_and.reduce(toggled),preserve=np.logical_and.reduce(stable),
                     both_clean=np.logical_and.reduce(toggled+stable),one=toggled[0],two=toggled[1],
                     **{op:switched[op] for op in TREAT})
        for tag,mask in dict(All=np.ones(n,dtype=bool),Receivers=clean[:2].all(0),Strict=clean.all(0)).items():
            group = result["panels"].setdefault(tag,dict(n=int(mask.sum()),pairs=len({tuple(sorted(v[:2]))for v,ok in
                                                        zip(cases(),mask)if ok}),results={}))
            vals = group["results"][name] = {}
            for op,w in flags.items():
                success = w.all(0)&mask
                vals[op] = dict(forward=int(w[0,mask].sum()),backward=int(w[1,mask].sum()),joint=int(success.sum()),
                    pairs=len({tuple(sorted(v[:2]))for v,ok in zip(cases(),success)if ok}),
                    indices=np.flatnonzero(success).tolist())
            if tag=="Receivers":
                print(key,tag,group["n"],name,{h:v["joint"]for h,v in vals.items()})
                if not idx:
                    assert vals["preserve"]["joint"]==group["n"] and not vals["delta"]["joint"]
    return result


def write(key,rows):
    dest = ROOT.parent/"tables"/("operator_"+key+".tex")
    dest.write_text("".join(" & ".join(map(str,row))+r" \\"+"\n"for row in rows))


def render(all_data):
    controls,change,details,geometry = [],[],[],[]
    for key,data in all_data.items():
        short = "2.5" if key=="q25" else "3.5"
        controls.append([short,*data["controls"],*[data["panels"][q][t]for q in ["Receivers","Strict"]for t in ["n","pairs"]]])
        for j,r in data["geometry"].items():
            geometry.append([short,j,*[f"{r[t]:.3f}"for t in ("norm","avg","lo","cos","hi")],r["positive"],
                             f"{100*r['energy']:.1f}",r["mismatch"],r["outputs"],r["joint"],f"{r['max_logit']:.3f}"])
        for tag,item in data["panels"].items():
            for layer,ops in item["results"].items():
                change.append([short,tag,layer,item["n"],*[ops[k]["joint"] for k in
                                 ("one","two","both","preserve","both_clean",*TREAT)]])
                if tag=="Receivers":
                    details.append([short,layer,*[ops[k][label]for k in ("both",*TREAT)for label in ("forward","backward")]])
    write("controls",controls)
    write("change",change)
    write("detail",details)
    write("geometry",geometry)


if __name__=="__main__":
    out = {k:analyze(k)for k in LEVELS if "--partial"not in sys.argv or
           (DATA/("operator_"+k+".json.gz")).exists()}
    assert out
    render(out)
    (ROOT/"operator_results.json").write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")

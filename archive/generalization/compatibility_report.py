"""Audit states and rescore each pair of operations for the alignment test."""
import gzip
import json
import numpy as np

from compatibility_plan import (ARMS, BASE, DATA, FIRST, KEY, LEVELS, PREFIX, PROBES,
                                ROOT, ROWS, calibration, prompts)
from channels_plan import assignments
from operator_report import unpack, normed, length
from checkpoints import MODELS


def read(name):
    obj = json.loads(gzip.decompress((DATA/f"{name}_{KEY}.json.gz").read_bytes()))
    assert obj["rows"]==ROWS and obj["key"]==KEY and obj["base"]==BASE
    meta = obj["meta"]
    assert (meta["name"],meta["revision"])==MODELS[KEY] and meta["prefix"]==PREFIX
    return obj


def certify_tokens(obj):
    meta = obj["meta"]
    lut = np.asarray(meta["digits"]+meta["nl"])
    assert len(lut)==11 and obj["fill"]==lut[-1]
    tokens = np.asarray(obj["tokens"])
    assert tokens.shape[:2]==(264,len(BASE))
    tok = np.concatenate([np.asarray(obj["probes"]),tokens.reshape(264*len(BASE),-1)])
    words = PROBES+[s for row in ROWS for s in prompts(row)]
    assert len(words)==len(tok) and (tok[:,:-7]==tok[0,:-7]).all()
    known = {}
    for z,s in zip(tok,words,strict=True):
        assert np.array_equal(z[[-6,-4,-2]],lut[[int(s[j])for j in (1,3,6)]])
        assert z[-5]==known.setdefault(s[2],z[-5])
    assert len(known)==len(set(known.values()))==2
    assert all(len(set(tok[:,i]))==1 for i in [-7,-3,-1])
    assert np.array_equal(np.flatnonzero(tok[118]!=tok[119]),[len(tok[0])-5])
    return lut


def directions(obj):
    assert obj["calibration"]==calibration() and len(PROBES)==120
    z = unpack(obj["states"])
    assert z.shape[:2]==(len(LEVELS),120) and np.array_equal(z[0],np.repeat(z[:1,:1],120,1)[0])
    nums = np.asarray(calibration())[:,0]
    ab = z[:,:118].reshape(len(LEVELS),59,2,-1)
    result = {}
    for p,q,c,h in ROWS:
        if (p,q)in result:
            continue
        group = [ab[:,nums==t].mean(1) for t in sorted(set(nums)-{p,q})]
        assert len(group)==6
        u = np.mean([v[:,1]-v[:,0] for v in group],axis=0)
        v = z[:,119]-z[:,118]
        n = group[-1].mean(1)-group[0].mean(1)
        n -= (n*normed(u)).sum(-1,keepdims=True)*normed(u)
        assert all(np.all(length(x[1:])>0) for x in [u,v,n])
        result[p,q] = u,normed(v)*length(u),normed(n)*length(u)
    return result


def verify(entries,axes,idx):
    assert set(map(int,entries))==set(FIRST)
    mismatch,coef,proj,total = 0,[],0.,0.
    sign = np.array([-1,-1,1,1])[:,None]
    for j in sorted(set(FIRST)):
        p,q,c,h = ROWS[j]
        u,v,n = [s[idx]for s in axes[p,q]]
        assert np.allclose(length(u),length(v)) and np.allclose(length(u),length(n))
        assert np.isclose(n@u,0.)
        coef.append(float(normed(u)@normed(v)))
        edits = unpack(entries[str(j)])
        assert edits.shape==(len(ARMS),4,len(u))
        state = dict(zip(ARMS,edits,strict=True))
        m,x = state["match"],state["mix"]
        assert np.array_equal(m[[2,3,0,1]],x)
        d = m-x
        line = (d@normed(u))[:,None]*normed(u)
        rest = d-line
        assert np.allclose((line*rest).sum(-1),0)
        count = FIRST.count(j)
        mismatch += int(np.any(m!=state["rebuild"],axis=-1).sum())*count
        proj += float((line**2).sum())*count
        total += float((d**2).sum())*count
        reference = {"line":x+line,"rest":x+rest,"rebuild":m,"noise":x+sign*n}
        for name,a in [("u",u),("v",v)]:
            reference.update({name:x+sign*a,"-"+name:x-sign*a,
                              "split_"+name:m-sign*a,"stay_"+name:m+sign*a})
        assert set(reference)==set(ARMS[2:])
        for k,b in reference.items():
            # Bound bfloat16 rounding and the reductions in the GPU edit.
            err = np.abs(state[k]-b)
            assert (err<=.004*np.abs(b)+3.e-5*(1+np.max(np.abs(b)))).all(),(idx,k,err.max())
    return dict(rebuilt=mismatch,min_cos=min(coef),max_cos=max(coef),
                energy=proj/total if total else 0.)


def flags(ids,truth):
    """One bit per method, operation of I and tuple. Require both totals and receivers."""
    shaped = ids.reshape(-1,2,2,2,len(ROWS),3)
    correct = shaped==truth[None,None,None,6:8]
    return correct.all((1,3,5))


def both_failed(z):
    return z[0].all(0)&~z[1].any(0)


def counts(z,subset,pairs):
    selected = z&subset[None,None]
    both = selected.all(1)
    result = {}
    for i,arm in enumerate(ARMS):
        a,b = selected[i]
        x = both[i]
        gain = x&~both[1]
        lost = both[1]&~x
        result[arm] = dict(m=int(a.sum()),s=int(b.sum()),joint=int(x.sum()),
                           gain=int(gain.sum()),loss=int(lost.sum()),ids=np.flatnonzero(x).tolist(),
                           pairs=len({tuple(t)for t in pairs[x]}))
    return dict(n=int(subset.sum()),pairs=len({tuple(t)for t in pairs[subset]}),
                ids=np.flatnonzero(subset).tolist(),arms=result)


def analyze():
    obj,prior = read("compatibility"),read("channels")
    assert obj["tokens"]==prior["tokens"] and obj["arms"]==ARMS
    assert list(map(int,obj["results"]))==LEVELS and prior["assignments"]==assignments()
    lut = certify_tokens(obj)
    axes = directions(obj)
    nums = np.asarray(ROWS)
    p,q,c,h = nums.T
    sums = np.stack([p+h,q+h,p+h,q+h,63+c,81+c,p+c,q+c,p+c,q+c])
    truth = lut[np.stack([sums//10,sums%10,np.full_like(sums,10)],axis=-1)]
    old_index = [10+assignments().index([r,i,(i+flip)%4])
                 for flip in (0,2)for r in (4,5)for i in range(4)]
    out = dict(levels={})
    for idx,(name,d) in enumerate(obj["results"].items()):
        geometry = verify(d["states"],axes,idx)
        ids,z = [np.asarray(d[k])for k in ("ids","scores")]
        assert ids.shape==(12+8*len(ARMS),len(ROWS),3)
        assert z.shape==ids.shape+(11,) and np.isfinite(z).all()
        known = np.isin(ids,lut)
        assert np.array_equal(ids[known],lut[z.argmax(-1)][known])
        if not idx:
            base = ids[:12],z[:12]
            clean = (ids[:10]==truth).all(-1)
            out["controls"] = clean.sum(1).tolist()
        for x,v in zip((ids,z),base,strict=True):
            assert np.array_equal(x[:12],v) and np.array_equal(x[10:12],x[4:6])
            if not idx:
                assert (x[12:].reshape(-1,4,*v.shape[1:])==v[None,6:10]).all()
        old_ids = np.asarray(prior["results"][name]["ids"])[old_index]
        old_mask = flags(old_ids,truth)
        mask = flags(ids[12:],truth)
        original = both_failed(old_mask)
        relevant = both_failed(mask)
        assert mask.shape==(len(ARMS),2,len(ROWS))
        geometry.update(output=int((ids[12:20]!=ids[-8:]).any(-1).sum()),
                        logit=float(np.abs(z[12:20]-z[-8:]).max()),
                        flip=int((mask[0].all(0)!=mask[-1].all(0)).sum()),
                        changed=int((ids[12:28]!=old_ids).any(-1).sum()),
                        earlier=int(original.sum()),retained=int((relevant&original).sum()))
        if int(name)==13:
            assert original.sum()==55 and old_mask[0].all(0).sum()==61
        subsets = {"All":np.ones(len(ROWS),bool),"Strict":clean.all(0),"Failures":relevant,
                   "Strict failures":relevant&clean.all(0),"Earlier":original}
        panels = {k:counts(mask,val,nums[:,:2]) for k,val in subsets.items()}
        out["levels"][name] = dict(geometry=geometry,panels=panels)
        print(name,geometry)
        for label in ("All","Failures"):
            scores = panels[label]["arms"]
            print(label,panels[label]["n"],"joint",[scores[t]["joint"]for t in ARMS])
    return out


def table(name,rows):
    path = ROOT.parent/"tables"/f"compatibility_{name}.tex"
    path.write_text("".join(" & ".join(map(str,r))+r" \\"+"\n" for r in rows))


def render(obj):
    names = ["Match","Mix","$v$","$-v$","$u$","$-u$","Noise",
             "Split $v$","Stay $v$","Split $u$","Stay $u$","Line","Rest","Rebuild"]
    all_rows,geo,subset = [],[],[]
    for level,y in obj["levels"].items():
        g = y["geometry"]
        panels = y["panels"]
        geo.append([level,f'{g["min_cos"]:.3f}',f'{g["max_cos"]:.3f}',f'{100*g["energy"]:.1f}',
                    g["rebuilt"],g["output"],g["flip"],f'{g["logit"]:.3f}',g["changed"],
                    g["earlier"],panels["Failures"]["n"],g["retained"]])
        if level=="0":
            continue
        for label,y in panels.items():
            subset.append([level,label,y["n"],y["pairs"],*[y["arms"][k]["joint"]
                           for k in ("match","mix","v","-v","u","-u","noise","line","rest")]])
        for arm,label in zip(ARMS,names,strict=True):
            a,b = [panels[t]["arms"][arm]for t in ("All","Failures")]
            all_rows.append([level,label,*[a[k]for k in ("m","s","joint","pairs","gain","loss")],
                             *[b[k]for k in ("m","s","joint","pairs")]])
    table("scores",all_rows)
    table("geometry",geo)
    table("subsets",subset)


if __name__=="__main__":
    result = analyze()
    render(result)
    (ROOT/"compatibility.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

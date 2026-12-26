"""Score two sources of information about the same subtotal independently."""
import gzip
import json
import sys

import numpy as np

from channels_plan import (BASE, DATA, LEVELS, PREFIX, ROOT, PAIRS, assignments,
                            cases, masks, prompts)
from checkpoints import MODELS

JOINT = ["aligned","inner","equals","i_first","e_first","other"]
AUX = ["aligned_leading","inner_leading","equals_leading","only_i","only_e"]
DETAIL = JOINT+AUX


def classify(grid,targets,left,right):
    """grid holds 264 rows by two backgrounds by 5 choices for I and for E."""
    assert grid.shape==(len(targets),2,5,5,3)
    rows = np.arange(2)
    # Center the two matched cells on p/p and q/q in that order.
    agreeing = grid[:,:,rows+left,rows+right]
    opposing = grid[:,:,rows+left,1-rows+right]
    only_i = grid[:,:,rows+left,4]
    only_e = grid[:,:,4,rows+right]
    a = targets[:,None]
    b = a[:,:,::-1]
    assert a.shape==(len(targets),1,2,3) and np.all(a[...,:2]!=b[...,:2])
    def hit(x,y):
        return np.all(x==y,axis=(-2,-1))
    def leading(x,y):
        return np.all(x[...,0]==y[...,0],axis=-1)
    same,same_first = hit(agreeing,a),leading(agreeing,a)
    iy,ey = hit(opposing,a),hit(opposing,b)
    ie = hit(opposing,np.concatenate((a[...,:1],b[...,1:]),axis=-1))
    ei = hit(opposing,np.concatenate((b[...,:1],a[...,1:]),axis=-1))
    assert (iy.astype(int)+ey+ie+ei<=1).all()
    result = dict(aligned=same,inner=same&iy,equals=same&ey,i_first=same&ie,e_first=same&ei,
                  other=same&~(iy|ey|ie|ei),aligned_leading=same_first,
                  inner_leading=same_first&leading(opposing,a),
                  equals_leading=same_first&leading(opposing,b),
                  only_i=hit(only_i,a),only_e=hit(only_e,a))
    assert np.array_equal(sum(result[k].astype(int) for k in JOINT[1:]),same.astype(int))
    assert not np.any((result["inner"]|result["i_first"])&~result["inner_leading"])
    assert not np.any((result["equals"]|result["e_first"])&~result["equals_leading"])
    return result


def evaluate(key):
    obj = json.loads(gzip.decompress((DATA/("channels_"+key+".json.gz")).read_bytes()))
    assert obj["base"]==BASE and obj["assignments"]==assignments() and obj["key"]==key
    meta,raw = obj["meta"],obj["results"]
    rows = cases()
    assert obj["rows"]==rows and meta["prefix"]==PREFIX and (meta["name"],meta["revision"])==MODELS[key]
    assert list(map(int,raw))==LEVELS[key]
    count = len(rows)
    lut = np.array(meta["digits"]+meta["nl"])
    assert len(lut)==11
    tokens = np.array(obj["tokens"])
    assert tokens.shape[:2]==(count,10)
    assert np.array_equal(tokens[:,:,:-7],np.broadcast_to(tokens[0,0,:-7],tokens[:,:,:-7].shape))
    for z,case in zip(tokens,rows,strict=True):
        for seq,s in zip(z,prompts(case),strict=True):
            assert np.array_equal(seq[[-6,-4,-2]],lut[[int(s[i]) for i in (1,3,6)]])
    ids,scores = [np.stack([np.asarray(z[t])for z in raw.values()])for t in ("ids","scores")]
    assert ids.shape==(5,60,count,3) and scores.shape==ids.shape+(11,)
    assert np.isfinite(scores).all()
    known = np.isin(ids,lut)
    assert np.array_equal(ids[known],lut[scores.argmax(-1)][known])
    for values in (ids,scores):
        assert (values[:,:10]==values[:1,:10]).all()
        assert (values[0,10:]==values[0,masks()]).all()
        assert (values[:,[10+24,10+49]]==values[:,[4,5]]).all()

    p,q,c,h = np.array(rows).T
    def expected(num):
        assert np.all((num>=10)&(num<100))
        return lut[np.stack([num//10,num%10,np.full_like(num,10)],axis=-1)]
    truth = np.stack([expected(y) for y in (p+h,q+h,p+h,q+h,63+c,81+c,p+c,q+c,p+c,q+c)])
    clean = (ids[0,:10]==truth).all(-1)
    assert not np.any(truth[:6,:,1,None]==truth[6:8,:,1].T)
    assert (truth[0,:,0]==truth[1,:,0]).all()
    targets = truth[6:8].swapaxes(0,1)
    assert np.all(targets[:,0,:2]!=targets[:,1,:2])
    ordinary = dict(zip(BASE,clean.sum(1).tolist(),strict=True))
    result = dict(ordinary=ordinary, panels={})
    # After seeing only four Qwen2.5 rows in Strict, also isolate target solvability.
    panels = dict(All=np.ones(count,dtype=bool),Targets=clean[6:].all(0),Strict=clean.all(0))
    for j,layer in enumerate(LEVELS[key]):
        grid = ids[j,10:].reshape(2,5,5,count,3).transpose(3,0,1,2,4)
        parts = {a+b:classify(grid,targets,2*(a=="S"),2*(b=="S")) for a,b in PAIRS}
        for name,mask in panels.items():
            item = result["panels"].setdefault(name,dict(n=int(mask.sum()),pairs=len(set(zip(p[mask],q[mask]))),results={}))
            data = item["results"][str(layer)] = {}
            both = {t:mask&z["aligned"].all(1) for t,z in parts.items()}
            local = both["MM"]&both["SS"]
            across = both["MS"]|both["SM"]
            paired = dict(**both,local=local,local_ms=local&both["MS"],local_sm=local&both["SM"],
                          local_neither=local&~across,
                          mult_alone=mask&parts["MM"]["only_i"].all(1),
                          sum_alone=mask&parts["SS"]["only_i"].all(1))
            record = item.setdefault("agreement",{})[str(layer)] = {}
            for t,s in paired.items():
                record[t] = dict(n=int(s.sum()),ids=np.flatnonzero(s).tolist(),
                                 pairs=len(set(zip(p[s],q[s]))),triples=len(set(zip(p[s],q[s],c[s]))))
            # Require both backgrounds and the same pattern in all four pairings.
            parts_all = {k:np.logical_and.reduce([z[k]for z in parts.values()]) for k in DETAIL}
            for src,obj in {**parts,"All":parts_all}.items():
                tab = data[src] = {}
                for index,label in enumerate(["63","81","Both"]):
                    def subset(z):
                        return z[:,index] if index<2 else z.all(1)
                    wins = {k:subset(v)&mask for k,v in obj.items()}
                    # Other includes switches of winning pattern between backgrounds/operations.
                    wins["other"] = wins["aligned"] & ~np.logical_or.reduce([wins[k] for k in JOINT[1:-1]])
                    nums = tab[label] = {k:int(v.sum())for k,v in wins.items()}
                    assert nums["aligned"]==sum(nums[k]for k in JOINT[1:])
                    if layer==0 and name in ("Targets","Strict"):
                        assert nums["inner"]==nums["only_i"]==nums["aligned"]==int(mask.sum())
                        assert not nums["only_e"]
                    if src=="All" and label=="Both":
                        nums["selected"] = {k:np.flatnonzero(wins[k]).tolist() for k in JOINT[:-1]}
                        nums["distinct"] = {k:len(set(zip(p[wins[k]],q[wins[k]]))) for k in JOINT[:-1]}
            if name=="All":
                print(key,layer,"all patterns",[data["All"]["Both"][t] for t in DETAIL])
    return result


def table(tag,rows):
    path = ROOT.parent/"tables"/("channels_"+tag+".tex")
    path.write_text("".join(" & ".join(map(str,t))+r" \\"+"\n" for t in rows))


def render(data):
    tuples = []
    for key,report in data.items():
        for panel,item in report["panels"].items():
            for level,z in item["agreement"].items():
                scores = [z[t]["n"] for t in ("MM","SS","MS","SM","local","local_ms","local_sm",
                                               "local_neither","mult_alone","sum_alone")]
                tuples.append(["2.5" if key=="q25" else "3.5",panel,level,item["n"],*scores,
                               z["local_neither"]["pairs"]])
    table("agreement",tuples)
    controls,grouped,detail = [],[],[]
    for key,report in data.items():
        short = "2.5" if key=="q25" else "3.5"
        strict = report["panels"]["Strict"]
        controls.append([short,*report["ordinary"].values(),strict["n"],strict["pairs"]])
        for panel,item in report["panels"].items():
            for i,z in item["results"].items():
                for name,x in z.items():
                    both = x["Both"]
                    if name=="All":
                        grouped.append([short,panel,i,item["n"],*[both[k]for k in DETAIL]])
                    elif panel=="All":
                        detail.append([short,i,name,*[x[t][k]for t in ["63","81","Both"] for k in JOINT[:-1]]])
    table("checks",controls)
    table("joint",grouped)
    table("detail",detail)


if __name__=="__main__":
    data = {k:evaluate(k)for k in LEVELS if "--partial" not in sys.argv or
            (DATA/("channels_"+k+".json.gz")).exists()}
    assert data
    render(data)
    (ROOT/"channels.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")

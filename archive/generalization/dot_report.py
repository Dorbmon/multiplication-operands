"""Audit the four corners, recover mixed derivatives and score the edited answers."""
import gzip
import json
import sys

import numpy as np

from dot_plan import CORNERS, DATA, HEADS, PANELS, ROOT, SETS, factor_id, names, rows, treatments
from factor_plan import label, names as factor_names
from across_report import columns


def read(stem):
    return json.loads(gzip.decompress((DATA/(stem+".json.gz")).read_bytes()))


def summarize(panel):
    obj = read("dot_"+panel)
    baseline = read("factor_"+panel)
    assert obj["items"]==baseline["items"]==rows(panel)
    assert obj["meta"]==baseline["meta"] and obj["prefix"]==baseline["prefix"]
    assert obj["names"]==names() and baseline["names"]==factor_names()
    assert obj["panel"]==baseline["panel"]==panel
    n,a,h,d = np.array(obj["items"]).T
    ids,score = [np.concatenate([z[q] for z in obj["batches"]],1) for q in ("ids","scores")]
    assert ids.shape==(len(names()),len(n),5) and score.shape==ids.shape+(11,) and np.isfinite(score).all()
    odds = np.concatenate([z["invalid"] for z in obj["batches"]],1)
    assert odds.shape==(len(names())-3,len(n),5)
    assert np.all((odds>=0)&(odds<=HEADS))
    lut = np.array([*range(15,25),198])
    inside = np.isin(ids,lut)
    assert np.array_equal(lut[score.argmax(-1)][inside],ids[inside])
    for arr in [ids,score]:
        idx = dict(zip(names(),arr))
        for name in idx:
            if name.endswith("_sham"):
                assert np.array_equal(idx[name],idx[name[:-5]])
            elif name.endswith("_later"):
                assert np.array_equal(idx[name][:,0],idx[name[:4]][:,0])
            elif name.endswith("_first"):
                assert np.array_equal(idx[name][:,0],idx[name[:-6]+"_all"][:,0])
    # Both panels repeat each n over a balanced list of target values.
    width = 7 if panel=="test" else 6
    assert np.array_equal(n.reshape(-1,width),np.broadcast_to(n[::width,None],(152,width)))
    assert np.array_equal(d.reshape(-1,width),np.broadcast_to(np.arange(10-width,10),(152,width)))
    geometry = {}
    for name in obj["batches"][0]["geometry"]:
        v = np.concatenate([z["geometry"][name] for z in obj["batches"]],2)
        assert v.shape==(2,4,len(n),HEADS) and np.isfinite(v).all()
        # The target contributes its value, never its query or key.
        # Only odds and probabilities must be identical across target digits.
        if name in ("dot","du","p","dp"):
            assert np.ptp(v.reshape(2,4,-1,width,HEADS),axis=3).max()==0
            v = v[:,:,::width]
        else:
            assert name in ("dz","err","length")
        geometry[name] = v
    g = geometry
    assert np.max(np.abs(g["dot"]-g["du"]))<1.e-4
    assert np.ptp(g["dot"].reshape(8,-1,HEADS),0).max()<1.e-5
    assert np.max(np.abs((g["p"][:,3]-g["p"][:,2])-(g["p"][:,1]-g["p"][:,0])-g["dp"][:,0]))<1.e-5
    result = dict(geometry=[],dot_error=float(np.max(np.abs(g["dot"]-g["du"]))),n=len(n),unique=len(n[::width]))
    for j in range(HEADS):
        du = g["dot"][0,0,:,j]
        r = dict(du=float(du.mean()),positive=int((du>0).sum()),
                 error=float(np.linalg.norm(g["err"][...,j])/np.linalg.norm(g["length"][...,j])))
        for i,b in enumerate("ah"):
            r[b] = dict(p=g["p"][i,:,:,j].mean(1).tolist(),dp=float(g["dp"][i,0,:,j].mean()),
                        dz=float(g["dz"][i,0,:,j].mean()))
        result["geometry"].append(r)

    y = {k:columns(q,q,lut)[0] for k,q in zip(names(),ids)}
    match = {k:(q==n*d).astype(int) for k,q in y.items()}
    base_ids = np.concatenate([v["ids"] for v in baseline["batches"]],1)
    anchors = {k:k for k in ("a","h","d")}
    anchors.update({b+"_"+c:label(factor_id(b,c)) for b in "ah" for c in CORNERS})
    result["differences"] = {}
    for k,v in anchors.items():
        arr = base_ids[factor_names().index(v)]
        before,_,same = columns(ids[names().index(k)],arr,lut)
        other = columns(arr,arr,lut)[0]
        result["differences"][k] = dict(strings=int((~same).sum()),num=int((other!=before).sum()),
                                         success=int(((other==n*d)!=(before==n*d)).sum()))
    masks = {"all":np.ones(len(n),bool),"clean":(y["a"]==n*a)&(y["h"]==n*h)&(y["d"]==n*d)}
    if panel=="test":
        masks["same"] = d>3
    result["panels"] = {}
    for name,mask in masks.items():
        unique,ix = np.unique(n[mask],return_inverse=True)
        size = np.bincount(ix)
        draw = np.random.default_rng(367480).multinomial(len(unique),np.ones(len(size))/len(size),10000)
        weights = 100*draw/(draw@size)[:,None]

        def estimate(x):
            r = x[mask]
            lo,hi = np.percentile(weights@np.bincount(ix,weights=r),[2.5,97.5])
            return dict(net=int(r.sum()),points=float(r.mean()*100),low=float(lo),high=float(hi))

        sub = result["panels"][name] = dict(n=int(mask.sum()),unique=len(unique),counts={})
        for k,w in match.items():
            sub["counts"][k] = int(np.sum(w[mask]))
        for back in "ah":
            a0,a1,b0,b1 = [match[back+"_"+v] for v in CORNERS]
            mix = b1-b0-a1+a0
            out = sub[back] = dict(mix=estimate(mix),edits={})
            for corner in ["00","11"]:
                records = out["edits"][corner] = {}
                k = back+"_"+corner
                for mode in treatments():
                    u = k+"_"+mode
                    gap = match[k]-match[u]
                    invalid = odds[names().index(u)-3,mask]
                    if not mode.startswith("prob"):
                        assert not invalid.any()
                    records[mode] = dict(hits=sub["counts"][u],removed=estimate(gap),left=estimate(mix-gap),
                                         lost=int(np.sum(gap[mask]>0)),gained=int(np.sum(gap[mask]<0)),
                                         out=int(invalid.sum()),early=int(invalid[:,0].sum()),
                                         cases=int((invalid.sum(1)>0).sum()))
    return result


def write(label,rows):
    path = ROOT.parent/"tables"/("dot_"+label+".tex")
    path.write_text("".join(" & ".join(map(str,row))+r" \\"+"\n" for row in rows))


def show(result):
    def fmt(z):
        return [f'{z[t]:.1f}' if abs(z[t])>=.05 else '0.0' for t in ("points","low","high")]
    main,geom = [],[]
    for name,data in result.items():
        tag = "1,2" if name=="test" else "2,3"
        print(tag,"dot error",data["dot_error"],"sensitivity",data["differences"])
        for j,r in enumerate(data["geometry"]):
            geom.append([tag,j,f'{r["du"]:.3f}',r["positive"],f'{r["error"]:.4f}',
                        *[f'{x:.3f}' for b in "ah" for x in (r[b]["dp"],r[b]["dz"])]])
        for s,panel in data["panels"].items():
            for b in "ah":
                main.append([tag,s.title(),b,panel["n"],*[panel["counts"][b+"_"+c] for c in CORNERS],
                             *fmt(panel[b]["mix"])])
        for b in "ah":
            q = data["panels"]["all"][b]
            table = []
            print(b,fmt(q["mix"]))
            for c,items in q["edits"].items():
                print(c,{k:round(v["removed"]["points"],1) for k,v in items.items() if k.endswith(("_all","_pair","_H7"))})
                for k,t in items.items():
                    op,heads = k.split("_")
                    table.append([c,op.title(),heads,t["hits"],t["lost"],t["gained"],*fmt(t["removed"]),
                                  *fmt(t["left"]),t["cases"]])
            write(name+"_"+b,table)
    write("geometry",geom)
    write("corners",main)


def main(partial=False):
    data = {key:summarize(key) for key in PANELS if not partial or (DATA/("dot_"+key+".json.gz")).is_file()}
    assert data
    show(data)
    (ROOT/"dot.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

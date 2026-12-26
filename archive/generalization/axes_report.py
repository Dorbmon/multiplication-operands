"""Verify the parameter comparison and score corresponding rows without model weights."""
import json
import numpy as np

from bridge_plan import DATA, DIGIT, KEYS, ROOT, source, digest

MAPS = {"aligned":"Tokens","permuted":"Permuted","identity":"Index",
        "profile":"Profile","shuffle":"Shuffled"}
LAYERS = list(range(3,32,4))


def evaluate(f):
    info = json.loads(str(f["metadata"]))
    assert info["layers"]==LAYERS and info["checkpoints"]=={k:list(DIGIT[k]) for k in KEYS}
    assert info["digests"]=={k:digest(k) for k in KEYS}
    for k in KEYS:
        assert [t for _,t in source(k)[2]["alphabet"]]==info["ids"]
    out = dict(embedding={},weight={})
    for m in MAPS:
        profile = m in ["profile","shuffle"]
        if not profile:
            index,back,x = (f[m+"_"+t] for t in ["index","back","scores"])
            assert x.shape==(2560,3) and np.max(abs(x))<=1.00001
            assert back.shape==(4096,) and index.shape==(2560,)
            assert 0<=min(index) and max(index)<len(back) and 0<=min(back) and max(back)<len(index)
            if m=="identity":
                assert np.array_equal(index,np.arange(2560))
            if m!="permuted":
                assert np.array_equal(x[:,0],x[:,1])
            out["embedding"][m] = dict(distinct=len(set(index)),mutual=int((back[index]==np.arange(2560)).sum()),
                ascending=int((np.diff(index)>0).sum()),sim=x.mean(0).tolist(),above=int((x[:,2]>.5).sum()))
        best = f[m+"_best"]
        y = f[m+"_values"]
        size = 256 if profile else 1024
        assert best.shape==((8,8,4,256) if profile else (8,8,1024)) and y.shape==best.shape+(2,)
        assert 0<=best.min() and best.max()<size
        assert np.max(abs(y))<=1.000001 and (y[...,1]>=y[...,0]).all()
        hit = best==np.arange(size)
        assert np.array_equal(hit,y[...,0]==y[...,1])
        correct = hit.reshape(8,8,4,256).sum(3)
        cosine = y[...,0].reshape(8,8,4,256).mean(3)
        out["weight"][m] = dict(hits=correct.tolist(),cos=cosine.tolist())
    return out


def render(data):
    def write(k,items):
        p = ROOT.parent/"tables"/("axes_"+k+".tex")
        p.write_text("".join(" & ".join(map(str,r))+r" \\"+"\n" for r in items))
    write("embed",[[MAPS[k],r["distinct"],r["mutual"] if k!="identity" else "--",r["ascending"],
                    *[f"{v:.4f}" for v in r["sim"]],r["above"]] for k,r in data["embedding"].items()])
    samples,groups = [],[]
    for k,row in data["weight"].items():
        v = np.array(row["hits"])
        c = np.array(row["cos"])
        t = v.sum(2)
        k0 = np.eye(8,dtype=bool)
        print(k,"same",t[k0].sum(),"other",t[~k0].min(),t[~k0].max(),"groups",v[4,4],v[5,5])
        for i,n in enumerate(LAYERS):
            h = t[i,~k0[i]]
            samples.append([MAPS[k],n,f"{c[i,i].mean():.4f}",t[i,i],min(h),max(h),
                            *v[i,i].tolist()])
            if n in (19,23):
                groups.append([MAPS[k],n,*[z for j in range(4) for z in
                                  (f"{c[i,i,j]:.3f}",v[i,i,j],v[i,~k0[i],j].max())]])
    write("layers",samples)
    write("groups",groups)


def main():
    with np.load(DATA/"axes.npz",allow_pickle=False) as f:
        result = evaluate(f)
    print(result["embedding"])
    render(result)
    (ROOT/"axes.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

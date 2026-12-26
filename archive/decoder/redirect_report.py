"""Measure accuracy after changing the matrix used for one operand's read."""
from collections import defaultdict
import json
import sys
import numpy as np

from common_report import N,B,D,T,resampler
from chain_report import table,count
from cutset_report import verify
from neutral_report import decode
from redirect_plan import maps,plans,PAIRS,SINGLE,H,MODES
from replay_full import grid
from settings import test,DATA,HERE

CONTRASTS=[
    ("9_equal","10_equal"),("11_equal","10_equal"),("12_equal","10_equal"),
    ("13_negative","13_equal"),("axis_equal","axis_negative"),("axis_equal","pair"),
    *[(h+"_equal",h+"_native") for h in H]]
CONTROLS={"ordinary":{"base":"78","pair":"base"},
          "swap":{"base":"base","pair":"78","7_native":"7","8_native":"8",
                "7_pool":"sum7","8_pool":"sum8","7-8_pool":"78_one_common",
                "7-8_equal":"78_one_common_size"}}

def verify_record(tag,tables):
    short=tag[0].upper()
    with np.load(DATA/f"redirect_{tag}.npz") as data:obs=dict(data)
    meta=json.loads(obs["meta"].item())
    verify({"meta":meta},tag)
    assert meta["rows"]==list(map(list,grid())) and meta["questions"]==test()
    w=obs["group"]
    maps_=maps(w)
    flat=w.astype("f8").reshape(7,-1)
    u=np.linalg.svd(flat[2:]/np.linalg.norm(flat[2:],axis=1,keepdims=True),full_matrices=False)[2][0]
    assert np.allclose(maps_["axis"].ravel(),u*np.sign(u@flat[2])*np.linalg.norm(flat[2]))
    for key,(a,b) in PAIRS.items():
        d=maps_[a]-maps_[b]
        assert np.allclose(maps_[key],maps_[a]-d@(np.linalg.pinv(d)@maps_[a]))
    out={}
    with np.load(DATA/f"common_{tag}.npz") as previous:
        common=json.loads(previous["meta"].item())
        for name in ("mean","right","source","prefix","rows","questions"):assert meta[name]==common[name]
        assert np.array_equal(w[0],previous["a"]) and np.array_equal(w[1],previous["b"])
        for kind,n in (("ordinary",539),("swap",2510)):
            ordinary=kind=="ordinary"
            rules=plans(ordinary)
            assert list(rules)==meta[kind]
            ids,gap,alpha,profile=[obs[kind+"_"+label] for label in ("ids","gap","alpha","profile")]
            assert ids.shape==gap.shape==(n,len(rules),4) and ids.dtype==np.int32
            assert profile.shape==(*ids.shape,3) and alpha.shape==(n,7)
            assert ids.min()>=0 and ids.max()<151936 and np.isfinite(gap).all() and gap.min()>=0
            assert np.isfinite(alpha).all() and 0<=alpha.min()<=alpha.max()<=1.000001
            assert np.isfinite(profile).all() and profile.min()>=0
            assert np.allclose(alpha[:,:2],previous[kind+"_profile"][:,0,0,:2],atol=1.e-6)
            dv=previous[kind+"_diff"].astype("f8")*(-1 if ordinary else 1)
            def norm(x):return np.linalg.norm(x,axis=1,keepdims=True)
            x=(alpha[:,0:1]*(dv@maps_["7"].T)+alpha[:,1:2]*(dv@maps_["8"].T))
            target=norm(x)
            worst=0.
            lengths={}
            for j,(name,spec) in enumerate(rules.items()):
                if name=="base":y=np.zeros_like(x)
                elif name=="pair":y=x
                else:
                    a=(alpha[:,int(spec.name)-7] if spec.how=="native" else alpha[:,:2].sum(1))
                    y=a[:,None]*(dv@maps_[spec.name].T)
                    if spec.how in ("equal","negative"):
                        y*=target/norm(y)
                        if spec.how=="negative":y=-y
                        assert np.allclose(profile[:,j,:,0],profile[:,j,:,1],atol=.0001,rtol=2.e-5)
                trial=np.column_stack((target,norm(y),norm(y-x if ordinary else y)))
                err=np.abs(profile[:,j,0]-trial)
                assert np.allclose(trial,profile[:,j,0],atol=.0001,rtol=2.e-5),(name,err.max())
                worst=max(worst,float(err.max()))
                lengths[name]=float(trial[:,1].mean())
            new_ids=dict(zip(rules,ids.swapaxes(0,1),strict=True))
            old_ids=dict(zip(common[kind],previous[kind+"_ids"].swapaxes(0,1),strict=True))
            diffs=[(new_ids[name]!=old_ids[ref]).any(1) for name,ref in CONTROLS[kind].items()]
            changes=[decode(new_ids[name])!=decode(old_ids[ref]) for name,ref in CONTROLS[kind].items()]
            tables["check"].append([short,kind,n,len(rules),count(gap==0),len(diffs),count(diffs),count(changes),f"{worst:.7f}"])
            out[kind]=dict(ids=new_ids,attention=alpha.mean(0).tolist(),lengths=lengths)
    return out

def score(tag,tables):
    short=tag[0].upper()
    d=verify_record(tag,tables)
    ordinary={k:decode(v)==T for k,v in d["ordinary"]["ids"].items()}
    baseline=ordinary["pair"]
    restore=ordinary["base"]
    ix={tuple(row):j for j,row in enumerate(test())}
    clean=baseline[[ix[n,b] for n,b,t in grid()]]&baseline[[ix[n,t] for n,b,t in grid()]]
    transfers={k:decode(y)==N*D for k,y in d["swap"]["ids"].items()}
    def hits(name):return count(transfers[name]&clean)
    comp=resampler(clean)
    out=dict(eligible=count(clean),normal={k:count(y) for k,y in ordinary.items()},
             transfers={k:dict(total=count(y),eligible=hits(k)) for k,y in transfers.items()},
             coefficients=d["swap"]["attention"],lengths=d["swap"]["lengths"],comparisons={})
    def row(head):
        names=[head+"_"+z for z in MODES]
        own=head+"_native"
        coefficient,own_len,own_hits=["--"]*3
        if head in H:
            coefficient=f"{out['coefficients'][int(head)-7]:.4f}"
            own_len=f"{out['lengths'][own]:.3f}"
            own_hits=hits(own)
        return [short,head,coefficient,own_len,own_hits,f"{out['lengths'][names[0]]:.3f}",
                *[hits(k) for k in names],*[count(ordinary[k]) for k in names]]
    for h in SINGLE:
        r=row(h)
        print(tag,*r,flush=True)
        tables["single"].append(r)
    for h in PAIRS:
        tables["pairs"].append([short,h,f"{out['lengths'][h+'_pool']:.3f}",
             *[z for k in (h+'_pool',h+'_equal') for z in [count(transfers[k]),hits(k),
                count(transfers[k]&~transfers['pair']&clean),count(~transfers[k]&transfers['pair']&clean)]]])
    for x,y in CONTRASTS:
        stats=out["comparisons"][x+" vs "+y]=comp(transfers[x],transfers[y])
        tables["delta"].append([short,x.replace("_","."),y.replace("_","."),*stats])
    for h in SINGLE:
        for how in MODES:
            k=h+"_"+how
            a=ordinary[k]
            native=h+"_native"
            tables["all"].append([short,h,how,count(transfers[native]) if native in transfers else "--",
                count(transfers[k]),count(a),count(a&~restore),count(~a&restore),
                count(a&~baseline),count(~a&baseline)])
    print(tag,count(clean),hits('pair'),count(restore),count(baseline))
    return out

def main(partial):
    tabs=defaultdict(list)
    out={tag:score(tag,tabs) for tag in ("original","new")
            if not partial or (DATA/f"redirect_{tag}.npz").exists()}
    if not partial:
        for name,rows in tabs.items():table("redirect_"+name,rows)
        (HERE/"redirect_results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main("--partial" in sys.argv)

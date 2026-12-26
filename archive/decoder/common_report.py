"""Check the shared projection and distinguish matched size from matched identity."""
from collections import defaultdict
import json
import sys

import numpy as np

from chain_report import table, count
from common_check import SAMPLES, OPTIONS
from common_plan import construct, plans, STAGES, EFFECTS, SEEDS, ROUTES
from cutset_report import fmt, verify
from neutral_report import decode
from replay_full import grid
from settings import test, DATA, HERE, snapshot
from upper_cpu import DIGEST, REV

N, B, D = np.array(grid()).T
T = np.prod(test(),axis=1)
METHODS = {"base":"No change", "7":"H7", "8":"H8", "78":"Pair",
           "sum7":"Sum on H7", "sum8":"Sum on H8", "gain":"Gain on H7"}
DISPLAY = {"one":"Same", "half":"Half", "twice":"Twice","opposite":"Opposite"}
DISPLAY.update({"random"+str(i):"Random "+str(i+1) for i in range(len(SEEDS))})
PAIRS = [("78_one_common","78_one_rest"),("78_one_common_size","78_one_rest_size"),
         ("78_one_common_size","78_opposite_common_size"),("78_one_common","78"),
         ("78_one_rest","78"),("7_one_common","7_one_rest"),("8_one_common","8_one_rest"),
         ("gain","78"),("sum7","78"),("sum8","78")]


def resampler(active):
    group = N[active]
    unique,ix = np.unique(group,return_inverse=True)
    rng = np.random.default_rng(23117)
    w = rng.multinomial(len(unique),np.ones(len(unique))/len(unique),size=10000)
    den = w @ np.bincount(ix)
    def paired(a,b):
        delta = (a.astype(int)-b)[active]
        u = (w@np.bincount(ix,weights=delta))/den
        return [count(delta>0),count(delta<0),
                *[fmt(100*x) for x in (delta.mean(),*np.quantile(u,[.025,.975]))]]
    return paired


def observe(tag,tables):
    with np.load(DATA/f"common_{tag}.npz") as src:
        obs = dict(src)
    meta = json.loads(obs["meta"].item())
    verify({"meta":meta},tag)
    assert meta["rows"] == list(map(list,grid())) and meta["questions"] == test()
    assert tuple(meta["effects"]) == EFFECTS and tuple(meta["stages"]) == STAGES
    maps = construct(obs["a"],obs["b"])
    short = tag[0].upper()
    summary = {}
    for kind,rows in (("ordinary",test()),("swap",grid())):
        opts = plans(kind=="ordinary")
        assert meta[kind] == list(opts)
        ids = obs[kind+"_ids"]
        gap, prof = obs[kind+"_gap"], obs[kind+"_profile"]
        dv = obs[kind+"_diff"].astype("f8")
        assert ids.shape == gap.shape == (len(rows),len(opts),4)
        assert prof.shape == (*ids.shape,4) and dv.shape == (len(rows),64)
        assert ids.min()>=0 and ids.max()<151936 and ids.dtype == np.int32
        assert np.isfinite(gap).all() and gap.min()>=0
        assert np.isfinite(prof).all() and (prof>=0).all() and (prof[...,:2] <= 1.000001).all()
        assert np.allclose(prof[:,:,0,:2],prof[:,:1,0,:2],atol=1.e-6)
        direct = obs[kind+"_reconstruction"].max(0)
        assert direct.max() < .0001
        x,y = (dv@obs[k].astype("f8").T for k in ("a","b"))
        alpha,beta = prof[:,0,0,:2].T[:, :,None]
        shift = dict(base=np.zeros_like(x),gain=1.55*x*alpha,sum7=(alpha+beta)*x,sum8=(alpha+beta)*y)
        shift.update({"7":alpha*x,"8":beta*y,"78":alpha*x+beta*y})
        worst = 0.
        lengths = {}
        for j,(key,rule) in enumerate(opts.items()):
            u = v = shift[rule.heads]
            if rule.space:
                # Check using the difference matrix, as in the second implementation.
                d = maps[rule.space]["d"]
                other = (u@np.linalg.pinv(d).T)@d.T
                v = u-other if rule.part=="common" else other
                if rule.matched:
                    v = v * (np.linalg.norm(u,axis=1)/np.linalg.norm(v,axis=1))[:,None]
                    assert np.allclose(prof[:,j,:,2],prof[:,j,:,3],rtol=1.e-5,atol=.0001)
            pair = np.stack([np.linalg.norm(t,axis=1) for t in (u,v)],1)
            assert np.allclose(pair,prof[:,j,0,2:],atol=.0001,rtol=2.e-5)
            worst = max(worst,float(np.max(np.abs(pair-prof[:,j,0,2:]))))
            lengths[key] = float(pair[:,1].mean())
        tables["checks"].append([short,kind,len(rows),len(opts),count(gap==0),
                                 *[f"{z:.7f}" for z in direct],f"{worst:.7f}"])
        summary[kind] = dict(ids=dict(zip(opts,ids.swapaxes(0,1),strict=True)),lengths=lengths,
                             alpha=alpha.ravel(),beta=beta.ravel())
    earlier = snapshot("cutset_"+tag)
    assert all(meta[k] == earlier["meta"][k] for k in ("mean","right"))
    sample = snapshot("common_check")
    assert sample["revision"] == REV and sample["sha256"] == DIGEST
    assert sample["rows"] == [list(grid()[i]) for i in SAMPLES]
    ordinary,swap = [summary[k]["ids"] for k in ("ordinary","swap")]
    def compare(name,a,b):
        a,b = np.asarray(a),np.asarray(b)
        assert a.shape == b.shape
        tables["cpu"].append([short,name,len(a),count((a!=b).any(1)),count(decode(a)!=decode(b))])
    compare("Ordinary",ordinary["base"],earlier["native"]["ids"])
    for key in OPTIONS:
        checked = sample["checks"][tag][key]
        assert checked["worst"]<1.e-9
        compare("Inside "+key.replace("_","."),swap[key][SAMPLES],checked["ids"])
    if tag=="original":
        fp = snapshot("from_weights")["grid"]
        old = {"base":"clean","7":"7","8":"8","78":"78",**{"78_"+i:i for i in ROUTES}}
        assert fp["pairs"] == meta["rows"]
        for key,source in old.items():
            compare("Full "+source,swap[key],fp[source]["ids"])
    j = {tuple(row):i for i,row in enumerate(test())}
    original = [j[n,b] for n,b,d in grid()]
    target = [j[n,d] for n,b,d in grid()]
    assert np.array_equal(swap["base"],ordinary["base"][original])
    clean = (decode(swap["base"]) == N*B) & (decode(ordinary["base"])[target] == N*D)
    return summary,clean,obs["swap_effects"]


def trace(tag,effects,tables):
    # Axes are question, head comparison, sublayer, new or cumulative, Gram entries.
    assert effects.shape == (2510,13,len(STAGES),2,3) and np.isfinite(effects).all()
    a,b,c = np.moveaxis(effects.astype("f8"),-1,0)
    assert a.min()>=0 and b.min()>=0
    den = np.sqrt(a*b)
    assert (den>0).all()
    cosine = c/den
    assert np.max(np.abs(cosine))<1.00001
    # At the read, attention scales both as positive multiples of the same difference.
    assert np.max(np.abs(cosine[:,0,0]-cosine[:,1,0])) < .0001
    assert np.max(np.abs(cosine[:,1,0]-cosine[:,7,0])) < .0001
    label = tag[0].upper()
    records = {}
    for i,s in enumerate(STAGES):
        values = []
        for j,mode in enumerate(EFFECTS):
            ix = (0,1,7)[j]
            at = cosine[:,ix,i]
            lengths = np.sqrt(a[:,ix,i]),np.sqrt(b[:,ix,i])
            values.append([*[f"{v:.3f}" for v in at.mean(0)],*[f"{z[:,0].mean():.3f}" for z in lengths]])
            records.setdefault(mode,{})[s] = dict(new=float(at[:,0].mean()),
                state=float(at[:,1].mean()), positive=count(at[:,0]>0),
                first=float(lengths[0][:,0].mean()),second=float(lengths[1][:,0].mean()))
        tables["trajectory"].append([label,s,*sum(values,[])])
    for j,mode in ((1,"unit"),(7,"small")):
        for h in range(8,14):
            r = cosine[:,j+h-8]
            stages = ("A16","M16","M17","M18","M19","M20","M21","M22","M23","Digits")
            tables["heads"].append([label,mode,"H"+str(h),
                                   *[f"{r[:,STAGES.index(k),0].mean():.3f}" for k in stages]])
    print("cosine",tag,[(s,round(t["new"],2)) for s,t in records["unit"].items()])
    return records


def analyze(tag,tables):
    data,clean,effects = observe(tag,tables)
    short = tag[0].upper()
    ordinary = {k:decode(v)==T for k,v in data["ordinary"]["ids"].items()}
    raw = data["swap"]["ids"]
    hit = {k:decode(v)==N*D for k,v in raw.items()}
    stayed = {k:decode(v)==N*B for k,v in raw.items()}
    ms = data["swap"]["lengths"]
    out = dict(eligible=count(clean),left=len(set(N[clean].tolist())),ordinary={k:count(x) for k,x in ordinary.items()},
               lengths=ms,results={},paired={},layers=trace(tag,effects,tables))
    compare = resampler(clean)
    for k,x in hit.items():
        h = out["results"][k] = dict(all=count(x),clean=count(clean&x),base=count(clean&stayed[k]),
                                    gain=count(clean & x & ~hit["78"]),lost=count(clean & ~x & hit["78"]))
        if k in METHODS:
            tables["baseline"].append([short,METHODS[k],count(clean),f"{ms[k]:.3f}",*h.values()])
        if k in ordinary:
            print(tag,k,"ordinary",count(ordinary[k]),"swap",h,flush=True)
    for k,ok in ordinary.items():
        tables["ordinary"].append([short,k.replace("_","."),count(ok),count(ordinary["base"]&~ok),
                                  count(ok&~ordinary["base"]),f"{data['ordinary']['lengths'][k]:.3f}"])
    for cfg,name in DISPLAY.items():
        for head in (("7","8","78") if cfg=="one" else ("78",)):
            for part in ("common","rest"):
                k = head+"_"+cfg+"_"+part
                unit = out["results"][k]
                size = out["results"][k+"_size"]
                tables["split"].append([short,head,name,part,f"{ms[k]:.3f}",*unit.values(),*size.values()])
    for first,second in PAIRS:
        q = compare(hit[first],hit[second])
        out["paired"][first+" vs "+second] = q
        tables["paired"].append([short,first.replace("_","."),second.replace("_","."),*q])
    for k in ("78","78_one_common","78_one_rest"):
        for group,active in [("All",np.ones_like(clean)),("Clean",clean)]:
            tables["route"].append([short,group,k.replace("_","."),count(active),count(hit[k]&active),
                                   *[count(active&hit[k+"_"+path]) for path in ROUTES]])
    return out


def main(partial):
    tables = defaultdict(list)
    summary = {}
    for tag in ("original","new"):
        if not (DATA/f"common_{tag}.npz").is_file() and partial:
            continue
        summary[tag] = analyze(tag,tables)
    if not partial:
        for k,rows in tables.items():
            table("common_"+k,rows)
        (HERE/"common_results.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)

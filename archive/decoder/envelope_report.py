"""Check every observed amplitude and solve the fixed-block digit inequalities."""
from collections import defaultdict
import json

import numpy as np

import order_report as order
from settings import DATA, HERE, test, development
from chain_report import count, table
from trace_plan import CELL


def intervals(b, s, x, own):
    # Score j is b[j]+t*s[j] with t measured *relative* to the
    # recipient's current activation. The final RMS divisor is common.
    assert np.unique(s).size == 10
    low = np.full_like(b, -np.inf)
    high = np.full_like(b, np.inf)
    for j in range(10):
        for k in range(10):
            if k == j:
                continue
            cut = (b[:,k]-b[:,j])/(s[j]-s[k])
            if s[j] > s[k]:
                low[:,j] = np.maximum(low[:,j],cut)
            else:
                high[:,j] = np.minimum(high[:,j],cut)
    valid = low <= high
    inside = np.maximum(low, x.min()-own[:,None]) <= np.minimum(high,x.max()-own[:,None])
    assert valid[:,s.argmin()].all() and valid[:,s.argmax()].all()
    assert (valid | ~inside).all()
    # Independently test membership by computing each of the ten scores.
    delta = x[None,:,None]-own[:,None,None]
    scores = b[:,None,:]+delta*s
    allowed = (low[:,None,:]<=delta) & (delta<=high[:,None,:])
    assert np.array_equal(scores == scores.max(-1,keepdims=True),allowed)
    fixed = allowed.any(1)
    assert (inside | ~fixed).all()
    return valid,inside,fixed,scores.argmax(-1)


def blocks(tag,tabs,meta,x,y,gap,expected,i,v,real):
    key = tag[0].upper()
    with np.load(DATA/f"lastpaths_{tag}.npz") as f:
        other = json.loads(f["meta"].item())
        z,top,g = (f[k] for k in ("values","top","gap"))
    for name in ("tag","prefix","revision","sha256","dev","questions","cell"):
        assert meta[name] == other[name]
    assert np.array_equal(x,z) and top.shape==(398,608,5,2)
    assert top.dtype==np.int32 and top.min()>=0 and top.max()<151936
    assert (top[...,0]!=top[...,1]).all()
    assert g.shape == top.shape[:-1] and (g>=0).all() and np.isfinite(g).all()
    raw = top[:,:,:,0]
    assert np.array_equal(y,raw[:,:,4]) and np.array_equal(gap,g[:,:,4])
    k = np.arange(398)
    assert (raw[k,k+210]==y[k,k+210,None]).all()
    tabs["pathscheck"].append([key,count(raw[:,:,0]!=expected+15),count(g==0),count(g<1.e-4),
                              *[count((r<15)|(r>24)) for r in np.moveaxis(raw,2,0)]])
    work = raw[i] == v[:,None,None]+15
    # Per request, permit a separate activation or require one that
    # also succeeded in the unrestricted computation at the same query.
    seen = work.any(1)
    same = (work & work[:,:,-1:]).any(1)
    stable = (work & (g[i]>=1.e-4)).any(1)
    def group(arr,pairs):
        return arr.reshape(-1,2,5).all(1) if pairs else arr
    for pairs,label in [(False,"Requests"),(True,"Pairs")]:
        direct = real[i,v]
        if pairs:
            direct = direct.reshape(-1,2).all(1)
        success = group(seen,pairs)
        for name,active,arr in (
                ("Any",np.ones(len(direct),bool),success),
                ("Stable",np.ones(len(direct),bool),group(stable,pairs)),
                ("Live",success[:,-1],success),
                ("Same",success[:,-1],group(same,pairs)),
                ("Outside",success[:,-1]&~direct,success),
                ("Together",success[:,-1]&~direct,group(same,pairs))):
            tabs["paths"].append([key,label,name,count(active),*map(count,arr[active].T)])
    return raw,g


def evaluate(tag, tabs):
    key = tag[0].upper()
    with np.load(DATA/f"envelope_{tag}.npz") as f:
        meta = json.loads(f["meta"].item())
        a,x,b,s,inv,y,gap,logits = (f[k] for k in
             ("first","values","intercept","direction","inv","winners","gap","digits"))
    assert (meta["revision"],meta["sha256"],meta["tag"],meta["prefix"],meta["cell"]) == (
        order.REV,order.DIGEST,tag,order.PROMPTS[tag],CELL)
    rows = test()
    ix = np.flatnonzero(order.PRODUCT>=100)
    assert meta["questions"]==[rows[k] for k in ix]
    assert meta["dev"]==[[n,m] for n,m in development() if n*m>=100]
    assert a.shape==(608,2) and x.shape==(608,) and b.shape==(398,10) and s.shape==(10,)
    assert y.shape==gap.shape==(398,608) and logits.shape==(398,608,10)
    assert inv.shape==(398,) and (inv>0).all() and gap.min()>=0
    assert (a.dtype,y.dtype)==(np.int32,np.int32) and np.all((y>=15)&(y<=24))
    for v in (x,b,s,inv,gap,logits):
        assert np.isfinite(v).all()
    assert all(z.dtype==np.float64 for z in (b,inv,s))
    assert all(z.dtype==np.float32 for z in (x,logits,gap))
    x = x.astype("f8")
    assert np.array_equal(np.take_along_axis(logits,(y-15)[...,None],axis=-1)[...,0],logits.max(-1))
    k = np.arange(len(ix))
    assert np.array_equal(a[210:,1],y[k,k+210])
    err = abs(b*inv[:,None]-logits[k,k+210]).max()
    assert err < 1.e-4
    with np.load(DATA/f"trace_scalar_{tag}.npz") as f:
        assert np.allclose(s,np.array(json.loads(f['meta'].item())['scores'])[:,CELL],atol=1e-12,rtol=0)
    with np.load(DATA/f"digit_space_{tag}.npz") as f:
        assert np.array_equal(a[210:],f["class_ids"][ix,0,:2])
    real,span,sample,expected = intervals(b,s,x,x[210:])
    dev = (y[:,:210,None]-15 == np.arange(10)).any(1)
    live = (y[:,:,None]-15 == np.arange(10)).any(1)
    tabs["checks"].append([key,f"{x.min():.2f}",f"{x.max():.2f}",len(np.unique(x)),
        count(gap==0),count(gap<1.e-4),f"{err:.6f}",count(y-15==expected),
        count(sample),count(span),count(real),count(live),count(live&~real)])

    _,_,path,old,acts,clean = order.read(tag,defaultdict(list))
    mask = clean & (order.GROUPS["Left"]|order.GROUPS["Right"])
    idx = order.IX.ravel()
    mapped = np.full(len(rows),-1,dtype=int)
    mapped[ix] = k
    assert (mapped[idx]>=0).all()
    diff = np.abs(x[210+mapped[idx]]-acts[:,0,0])
    assert diff.max()<0.01
    use = np.repeat(mask,2)
    ii, jj = order.IX[mask].ravel(), order.IX[mask,::-1].ravel()
    i,j = mapped[ii],mapped[jj]
    u,v = order.TENS[ii],order.TENS[jj]
    assert (u!=v).all() and (u+15==a[210+i,1]).all() and (v+15==a[210+j,1]).all()
    z = old[use]
    m = np.arange(len(i))
    margin = z[m,:,v]-z[m,:,u]
    gain = margin[:,1]>margin[:,0]
    actual = path[use,1,1]-15==v
    own = y[i,j+210]-15 == v
    assert (gain|~actual).all()
    less = margin[:,1]<0
    wrong = gain&~actual
    tabs["margin"].append([key,len(i),count(gain),count(wrong),count(wrong&less),
                          count(wrong&(margin[:,1]==0)), count(wrong&(margin[:,1]>0)),
                          f"{np.median(-margin[gain,0]):.2f}",
                          f"{np.median((margin[:,1]-margin[:,0])[gain]):.2f}"])
    options = [actual,own,dev[i,v],live[i,v],sample[i,v],span[i,v],real[i,v]]
    both = [r.reshape(-1,2).all(1) for r in options]
    for label, subset in [("All",v>=0),("Ends",(v==0)|(v==9)),("Inside",(v>0)&(v<9)),
                          *[(str(t),v==t) for t in range(10)]]:
        row = [key,label,count(subset),*[count(r&subset) for r in options],
               count(subset&live[i,v]&~real[i,v])]
        tabs["digits"].append(row)
    tabs["digits"].append([key,"Pairs",len(i)//2,*[count(r) for r in both],count(both[3]&~both[-1])])
    for j,query in enumerate((order.GROUPS["Left"],order.GROUPS["Right"])):
        s0 = query[mask]
        tabs["paired"].append([key,["Left","Right"][j],count(s0),*[count(r&s0) for r in both],
                               count(s0&both[3]&~both[-1])])
    # Ambiguous winners are retained in the main counts. Check the effect
    # of requiring a gap of at least 0.0001 at every successful switch.
    stable = ((y[:,:,None]-15==np.arange(10)) & (gap[:,:,None]>=1.e-4)).any(1)
    tabs["stable"].append([key,f"{diff.max():.6f}",count(stable[i,v]),count(stable[i,v].reshape(-1,2).all(1)),
                           count(own&(gap[i,j+210]>=1.e-4))])
    top,g = blocks(tag,tabs,meta,x,y,gap,expected,i,v,real)
    print(tag,tabs["checks"][-1],tabs["margin"][-1],tabs["stable"][-1],tabs["digits"][-1])
    return dict(meta=meta,x=x,b=b,s=s,raw=top,g=g,mask=mask,mapped=mapped,real=real)


def example(o,n,tabs):
    """Choose an illustrative single request, conditional on both observed layouts."""
    assert np.array_equal(o["s"],n["s"]) and np.array_equal(o["mapped"],n["mapped"])
    assert o["meta"]["dev"]==n["meta"]["dev"] and o["meta"]["questions"]==n["meta"]["questions"]
    ids = order.IX[o["mask"]&n["mask"]]
    ix,jx = ids.ravel(),ids[:,::-1].ravel()
    i,j = o["mapped"][ix],o["mapped"][jx]
    v = order.TENS[jx]
    dev = o["meta"]["dev"]
    within = np.array([q not in [[21,4],[58,6],[87,3]] for q in dev])
    valid = within[None,:] & (~o["real"][i,v] & ~n["real"][i,v])[:,None]
    gaps = np.full(valid.shape,np.inf)
    for data in (o,n):
        for arm in (2,4):
            valid &= data["raw"][i,:210,arm]==v[:,None]+15
            gaps = np.minimum(gaps,data["g"][i,:210,arm])
    assert valid.any()
    u,r = np.unravel_index(np.where(valid,gaps,-1).argmax(),gaps.shape)
    recipient,digit = i[u],v[u]
    for tag,data in zip("ON",(o,n),strict=True):
        b,s = data["b"][recipient],data["s"]
        cuts = [(k,(b[k]-b[digit])/(s[digit]-s[k])) for k in range(10) if k!=digit]
        lower,lo = max(((k,h) for k,h in cuts if s[k]<s[digit]),key=lambda z:z[1])
        upper,hi = min(((k,h) for k,h in cuts if s[k]>s[digit]),key=lambda z:z[1])
        assert lo>hi
        q = data["meta"]["questions"]
        row=[tag,len(i),count(valid.any(1)),*q[recipient],*q[j[u]],*dev[r],int(digit),
             lower,f"{lo:.2f}",upper,f"{hi:.2f}",f"{data['x'][r]-data['x'][210+recipient]:.2f}",
             *(data["raw"][recipient,r,:]-15).tolist(),f"{data['g'][recipient,r,2]:.3f}",
             f"{data['g'][recipient,r,4]:.3f}"]
        print(row)
        tabs["example"].append(row)


def overlap(pair):
    """Keep each recipient and requested digit once, irrespective of the other factors."""
    ix = order.IX[pair["mask"]]
    idx = pair["mapped"][ix.ravel()]
    v = order.TENS[ix[:,::-1].ravel()]
    full = pair["raw"][idx,:,-1]==v[:,None]+15
    live = full.any(1)
    only_m = ((pair["raw"][idx,:,2]==v[:,None]+15)&full).any(1)
    only_a = ((pair["raw"][idx,:,1]==v[:,None]+15)&full).any(1)
    fixed = pair["real"][idx,v]
    def groups(keys,keep,possible,m,a):
        return [set(keys),set(keys[keep]),set(keys[keep&~possible]),
                set(keys[keep&~possible&m]),set(keys[keep&~possible&a])]
    def two(h):
        return h.reshape(-1,2).all(1)
    return (groups(np.flatnonzero(pair["mask"]),*map(two,(live,fixed,only_m,only_a)))+
            groups(10*idx+v,live,fixed,only_m,only_a))


def main():
    tabs = defaultdict(list)
    a,b = [evaluate(tag,tabs) for tag in ("original","new")]
    example(a,b,tabs)
    left,right = overlap(a),overlap(b)
    common = [u&v for u,v in zip(left,right,strict=True)]
    tabs["coverage"] = [[k,*map(len,part)] for k,part in zip(("O","N","Both"),(left,right,common),strict=True)]
    tabs["slope"].append([f"{v:.5f}" for v in a["s"]])
    for k,v in tabs.items():
        # The example uses identical inputs in both layouts.
        table("envelope_"+k,[[r[0],*r[10:]] for r in v] if k=="example" else v)
    (HERE/"envelope_results.json").write_text(json.dumps(tabs,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

"""Causal checks and score four pre-specified answers from one fixed prompt."""
import json
import sys

import numpy as np
from columns_plan import (AT, CORE, DATA, EXCLUDE, KEYS, ONE, ORDER, PROMPTS,
                          ROOT, SITES, label, modes, names, rows)
from plan import table
from checkpoints import MODELS

TITLES = {"q25":"Qwen2.5","q4":"Qwen4"}


def uncertainty(n):
    u,inv = np.unique(n,return_inverse=True)
    counts = np.bincount(inv)
    draws = np.random.default_rng(19547).multinomial(len(u),np.ones(len(u))/len(u),10000)
    w = draws/(draws@counts)[:,None]
    def gap(a,b):
        z = a.astype(float)-b
        g = z.reshape(len(n),-1).mean(1)
        p = 100*w@np.bincount(inv,weights=g)
        lo,hi = np.percentile(p,[2.5,97.5])
        return dict(gains=int((z>0).sum()),losses=int((z<0).sum()),
                    points=float(g.mean()*100),lo=float(lo),hi=float(hi))
    return gap


def analyze(key,tag):
    obj = table("columns_"+key+"_"+tag)
    assert (obj["key"],obj["tag"])==(key,tag)
    assert obj["rows"]==rows() and obj["names"]==names(key)
    assert obj["source"]==AT[key] and obj["one"]==ONE[key]
    assert {int(k):v for k,v in obj["core"].items()}==CORE[key]
    assert {int(k):v for k,v in obj["sites"].items()}==SITES[key]
    meta = obj["meta"]
    assert (meta["name"],meta["revision"])==MODELS[key]
    assert meta["prefix"]==PROMPTS[tag] and not meta["bos"]
    vocab = np.array(meta["digits"]+meta["nl"])
    assert vocab.shape==(11,) and len(set(vocab))==11
    n,b,d,m,r,e = np.array(obj["rows"]).T
    p,q,s,t = ordinary = np.stack([n*b,n*d,m*e,r*e])
    assert len(set(n))==43 and len(n)==147 and (b<d).all()
    assert np.all((e!=b)&(e!=d)) and np.all((m<r)&(m%10==r%10))
    assert np.all((p//100==ordinary//100)&(p>=100))
    assert all(len(set(tens))==4 for tens in (ordinary//10%10).T)
    assert np.all((s%10==t%10)&(s%10!=0)&(p%10!=q%10)&(p%10!=s%10)&(q%10!=s%10))
    for u,v in ((n,b),(n,d),(m,e),(r,e)):
        assert not set(zip(u,v)) & EXCLUDE
    donor = np.stack([s,s,t,t],1)
    read = np.stack([p,q,p,q],1)
    want = 10*(donor//10)+read%10
    for a in (n,m,r):
        assert np.all((want%a[:,None]!=0)|(want//a[:,None]>9))
    def tok(values):
        return vocab[np.stack([values//100,values//10%10,values%10,np.full_like(values,10)],-1)]
    parts = obj["parts"]
    assert [len(part["ids"][0]) for part in parts]==[
        min(obj["bs"],len(n)-j) for j in range(0,len(n),obj["bs"])]
    ys,logits,used = [np.concatenate([part[k] for part in parts],1) for k in ("ids","scores","used")]
    assert ys.shape==(len(names(key)),len(n),4) and logits.shape==ys.shape+(11,)
    assert np.isfinite(logits).all() and (ys>=0).all() and used.shape==(4,len(n))
    digit = np.isin(ys,vocab)
    assert np.array_equal(ys[digit],vocab[logits.argmax(-1)][digit])
    ids,z = [dict(zip(names(key),v,strict=True)) for v in (ys,logits)]
    for v in (ids,z):
        assert np.array_equal(v["sham_b"],v["n"])
        assert np.array_equal(v["sham_d"],v["edited"])
    ok = (ys[:4]==tok(ordinary)).all((0,2))
    good = ok & (ids["edited"]==tok(q)).all(1)
    labels = {t:[label(t,u,v) for u,v in ORDER] for t in modes(key)}
    out = {t:np.stack([ids[k] for k in keys],1) for t,keys in labels.items()}
    # All and Full give H the same history if the hundreds token agrees.
    # The complete scores predicting the next digit must agree as well.
    for j,(u,v) in enumerate(ORDER):
        ref = "n" if v=="b" else "edited"
        a = label("full",u,v)
        h = label("all",u,v)
        for source in ("all","core","other","one"):
            name = label(source,u,v)
            assert np.array_equal(ids[name][:,0],ids[ref][:,0])
            assert np.array_equal(z[name][:,0],z[ref][:,0])
        same = ids[a][:,0]==ids[h][:,0]
        assert np.array_equal(ids[a][same,1],ids[h][same,1])
        assert np.array_equal(z[a][same,1],z[h][same,1])
        assert np.array_equal(ids[a][~used[j]],ids[ref][~used[j]])
    contrasts = [("all","full"),("core","other"),("all","core"),("all","one")]
    return summarize(key, tag, n, p, q, e, donor, read, want, tok, ok, good, ordinary, ys, ids, out, int(used.sum()), contrasts)


def summarize(key,tag,n,p,q,e,donor,read,want,tok,ok,good,ordinary,ys,ids,out,active,contrasts):
    references = dict(split=want,donor=donor,read=read,original=p[:,None],factor=(n*e)[:,None],
                      flipped=want[:,[2,3,0,1]],reversed=want[:,[1,0,3,2]])
    hits = {k:(v==tok(want)).all(-1) for k,v in out.items()}
    panel = dict(inputs=len(set(n)),active=active,clean=ok.tolist(),edited=good.tolist(),
                 ordinary=(ys[:4]==tok(ordinary)).all(2).sum(1).tolist(),
                 read=int((ids["edited"]==tok(q)).all(1).sum()),panels={})
    for name,test in (("Raw",np.ones_like(ok)),("Clean",ok),("Read",good)):
        assert test.any()
        paired = uncertainty(n[test])
        rec = panel["panels"][name] = dict(n=int(test.sum()),left=len(set(n[test])),
                                         scores={},comparisons=[])
        for k,v in out.items():
            full = hits[k][test]
            pref = (v[:,:,:2]==tok(want)[:,:,:2]).all(2)[test]
            rec["scores"][k] = dict(
                **{i:int((v==tok(y)).all(-1)[test].sum()) for i,y in references.items()},
                prefix=int(pref.sum()),first=int((v[:,:,0]==tok(want)[:,:,0])[test].sum()),
                both_read=int(full.reshape(-1,2).all(1).sum()),
                both_donor=int(full.reshape(-1,2,2).all(1).sum()),four=int(full.all(1).sum()),
                prefix4=int(pref.all(1).sum()),cases=np.flatnonzero(hits[k].all(1)&test).tolist())
        for a,c in contrasts:
            x,y = hits[a][test],hits[c][test]
            rec["comparisons"].append(dict(a=a,b=c,every=paired(x,y),four=paired(x.all(1),y.all(1))))
    print(key,tag,panel["ordinary"],int(ok.sum()),int(good.sum()),panel["active"])
    for mode,v in panel["panels"]["Raw"]["scores"].items():
        print(" ",mode,[v[k] for k in ("first","prefix","split","both_read","both_donor","four",
                                       "donor","read","flipped","reversed")])
    return panel


def render(results):
    counts,alternatives,pairs,checks,repeat = [],[],[],[],[]
    for key,group in results.items():
        for tag,panel in group.items():
            head = [TITLES[key],"O" if tag=="original" else "F"]
            checks.append([*head,*panel["ordinary"],panel["read"],sum(panel["clean"]),
                           sum(panel["edited"]),panel["active"]])
            for test,p in panel["panels"].items():
                for mode,s in p["scores"].items():
                    counts.append([*head,test,mode.title(),p["n"],p["left"],*[s[k] for k in
                                  ("first","prefix","split","both_read","both_donor","prefix4","four")]])
                    if test=="Raw":
                        alternatives.append([*head,mode.title(),*[s[k] for k in
                                     ("split","donor","read","original","factor","flipped","reversed")]])
                if test=="Raw":
                    for c in p["comparisons"]:
                        data = [x for v in (c["every"],c["four"]) for x in
                                [v["gains"],v["losses"],*[f"{v[j]:.1f}" for j in ("points","lo","hi")]]]
                        pairs.append([*head,c["a"].title(),c["b"].title(),*data])
        if len(group)==2:
            for mode in modes(key):
                a,b = [set(group[k]["panels"]["Raw"]["scores"][mode]["cases"]) for k in PROMPTS]
                x,y = [set(np.flatnonzero(group[k]["edited"])) for k in PROMPTS]
                repeat.append([TITLES[key],mode.title(),len(a),len(b),len(a&b),
                               len(x&y),len(x&y&a&b)])
    for k,d in dict(counts=counts,other=alternatives,paired=pairs,checks=checks,repeat=repeat).items():
        (ROOT.parent/"tables"/("columns_"+k+".tex")).write_text(
            "".join(" & ".join(map(str,line))+r" \\"+"\n" for line in d))


def main(partial=False):
    results = {key:{tag:analyze(key,tag) for tag in PROMPTS if not partial or
                   (DATA/("columns_"+key+"_"+tag+".json.gz")).exists()} for key in KEYS}
    render(results)
    (ROOT/"columns.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

"""Score the four-answer reset study and compare continuations after identical prefixes."""
import json
import sys
import numpy as np

from plan import table
from columns_report import summarize
from reset_plan import (SOURCES, MODES, EXTRA, NAMES, READS, DATA, ROOT, ORDER, SITES, AT, PROMPTS,
                        label, role, rows, pairs)


def matched(n,eligible,prefix,x,y):
    # Choose requests with the correct first two tokens, then resample
    # whole left operands, always keeping the two methods together.
    use = prefix&eligible[:,None]
    assert use.any()
    u,inv = np.unique(np.broadcast_to(n[:,None],prefix.shape)[use],return_inverse=True)
    ratio = np.bincount(inv,weights=(x[use].astype(int)-y[use]))
    den = np.bincount(inv)
    idx = np.random.default_rng(23703).integers(len(u),size=(10000,len(u)))
    values = 100*ratio[idx].sum(1)/den[idx].sum(1)
    lo,hi = np.percentile(values,[2.5,97.5])
    return dict(n=int(use.sum()),left=len(u),reset=int(x[use].sum()),keep=int(y[use].sum()),
                win=int((use&x&~y).sum()),loss=int((use&~x&y).sum()),
                pp=100*float(ratio.sum()/den.sum()),low=float(lo),high=float(hi))


def evaluate(tag):
    obj = table("reset_q4_"+tag)
    old = table("columns_q4_"+tag)
    assert obj["tag"]==tag and obj["key"]=="q4" and obj["rows"]==rows()==old["rows"]
    assert obj["names"]==NAMES and obj["helpers"]==[NAMES.index(k) for k in READS]
    assert obj["meta"]==old["meta"] and obj["meta"]["prefix"]==PROMPTS[tag]
    assert obj["source"]==AT["q4"] and obj["sites"]=={str(k):v for k,v in SITES["q4"].items()}
    vocab = np.array(obj["meta"]["digits"]+obj["meta"]["nl"])
    n,b,d,m,r,e = np.array(obj["rows"]).T
    p,q,s,t = ordinary = np.stack([n*b,n*d,m*e,r*e])
    donor = np.stack([s,s,t,t],1)
    read = np.stack([p,q,p,q],1)
    want = 10*(donor//10)+read%10
    assert np.all(np.diff(np.sort(want,axis=1),axis=1)>0)
    for col in [n,m,r]:
        assert not ((want[:,:,None]==col[:,None,None]*np.arange(1,10))).any()
    def tok(v):
        return vocab[np.stack([v//100,v//10%10,v%10,np.full_like(v,10)],-1)]
    assert [len(part["ids"][0]) for part in obj["parts"]]==[
        min(obj["bs"],len(n)-j) for j in range(0,len(n),obj["bs"])]
    ys,z,on = [np.concatenate([a[k] for a in obj["parts"]],1) for k in ("ids","scores","used")]
    assert ys.shape==(len(NAMES),147,4) and z.shape==ys.shape+(11,) and on.shape==(8,147)
    assert np.isfinite(z).all() and (ys>=0).all()
    known = np.isin(ys,vocab)
    order = np.argsort(vocab)
    assert np.array_equal(ys[known],vocab[order][z[...,order].argmax(-1)][known])
    ids,scores = [dict(zip(NAMES,v,strict=True)) for v in (ys,z)]
    for values in (ids,scores):
        for col,ref in zip("bd",("n","edited")):
            assert np.array_equal(values["sham_"+col],values[ref])
        for u,v in ORDER:
            for stem in SOURCES:
                a,c = [values[label(stem+"_"+w,u,v)] for w in ("keep","reset")]
                assert np.array_equal(a[:,:2],c[:,:2])
            for mode in MODES+EXTRA:
                k = role(mode,u,v)
                if "_full_" not in k:
                    ref = "edited" if READS.get(k) in ("all","omit") else "n"
                    assert np.array_equal(values[k][:,0],values[ref][:,0])
                if mode.startswith("copy"):
                    assert np.array_equal(values[k][:,1],values[u][:,1])
                if mode in EXTRA:
                    prior = v if mode.endswith("omit") else "b"
                    j = label(mode.rsplit("_",1)[0],u,prior)
                    assert np.array_equal(values[k][:,:2],values[j][:,:2])
        for j,(u,v) in enumerate(ORDER):
            ref = "edited" if v=="d" else "n"
            for site,start in (("XE",0),("XH",4)):
                absent = ~on[start+j]
                # If the expert was absent at the common tens query, that
                # two-token prefix must agree with the unchanged calculation.
                assert np.array_equal(values[label(site+"_keep",u,v)][absent,:2],values[ref][absent,:2])
    clean = (ys[:4]==tok(ordinary)).all((0,2))
    good = clean & (ids["edited"]==tok(q)).all(1)
    full = {t:np.stack([ids[role(t,u,v)] for u,v in ORDER],1) for t in MODES+EXTRA}
    active = dict(E=int(on[:4].sum()),H=int(on[4:].sum()))
    result = summarize("q4",tag,n,p,q,e,donor,read,want,tok,clean,good,ordinary,ys,ids,full,active,list(pairs()))
    prev = dict(zip(old["names"],np.concatenate([a["ids"] for a in old["parts"]],1),strict=True))
    names = {t:t for t in NAMES[:7]}
    for a,old_name in (("XE_full","full"),("ME_full","whole")):
        names.update({label(a,u,v):label(old_name,u,v) for u,v in ORDER})
    result["layout"] = {k:int((ids[k]!=prev[y]).any(1).sum()) for k,y in names.items()}
    for panel,test in (("Raw",np.ones(len(n),dtype=bool)),("Clean",clean),("Read",good)):
        rec = result["panels"][panel]
        rec["conditional"] = {}
        for k in SOURCES:
            a,c = [full[k+"_"+t] for t in ("reset","keep")]
            assert np.array_equal(a[:,:,:2],c[:,:,:2])
            x,y = a==tok(want),c==tok(want)
            pref = x[:,:,:2].all(2)
            if (pref&test[:,None]).any():
                rec["conditional"][k] = matched(n,test,pref,x.all(2),y.all(2))
        for k,v in full.items():
            both = (v==tok(want)).all(2)[test].reshape(-1,2)
            cell = rec["scores"][k]
            cell.update(b=int(both[:,0].sum()),d=int(both[:,1].sum()))
            assert cell["split"]==cell["b"]+cell["d"]
    return result


def save(name,rows):
    file = ROOT.parent/"tables"/("reset_"+name+".tex")
    file.write_text("".join(" & ".join(map(str,row))+" "+chr(92)*2+"\n" for row in rows))


def render(data):
    scores,paired,conditions,checks,stable = [],[],[],[],[]
    label = lambda s:s.replace("_"," ")
    def fmt(value):
        return f"{value:.1f}"
    for tag,z in data.items():
        phase = tag[0].upper()
        gap = z["layout"]
        checks.append([phase,*z["ordinary"],z["read"],sum(z["clean"]),sum(z["edited"]),*z["active"].values(),
                       *[sum(v for k,v in gap.items() if k.startswith(t)) for t in ("XE_full","ME_full")]])
        for panel in ("Raw","Read"):
            p = z["panels"][panel]
            for k,q in p["scores"].items():
                if panel=="Raw":
                    scores.append([phase,label(k),*[q[t] for t in ("first","prefix","b","d","split","four",
                        "prefix4","both_read","both_donor","donor","read")]])
            for k,q in p["conditional"].items():
                conditions.append([phase,panel,k,*[q[t] for t in ("n","left","reset","keep","win","loss")],
                    *[fmt(q[t]) for t in ("pp","low","high")]])
            for row in p["comparisons"]:
                if panel=="Read" and row["a"]!="ME_reset":
                    continue
                paired.append([phase,panel,label(row["a"]),label(row["b"]),
                   *[item for mode in ("every","four") for g in [row[mode]]
                     for item in (g["gains"],g["losses"],fmt(g["points"]),fmt(g["lo"]),fmt(g["hi"]))]])
    save("checks",checks)
    save("scores",scores)
    save("matched",conditions)
    save("contrasts",paired)
    if len(data)==2:
        for k in MODES+EXTRA:
            out = [label(k)]
            for panel in ("Raw","Read"):
                first,second = [d["panels"][panel]["scores"][k] for d in data.values()]
                shared = set(first["cases"])&set(second["cases"])
                out.extend([first["split"],second["split"],first["four"],second["four"],len(shared)])
            stable.append(out)
        save("stable",stable)


if __name__=="__main__":
    tags = [t for t in PROMPTS if "--partial" not in sys.argv or (DATA/("reset_q4_"+t+".json.gz")).is_file()]
    assert tags
    result = {k:evaluate(k) for k in tags}
    render(result)
    (ROOT/"reset.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

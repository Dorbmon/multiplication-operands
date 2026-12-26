"""Compare two identical tokens at matched absolute and relative positions."""
import gzip
import json
import sys
import numpy as np

from newline_plan import (VARIANTS, EXPERT, ANCHORS, CHAT, TEMPLATES, DATA, ROOT, MODELS, SITES,
                          sample, items, layout, plan, coordinates)
from chat_plan import read as earlier

LABELS = dict(zip(CHAT,("0.8B","4B","Gemma 4","Qwen4"),strict=True))
PROMPT = dict(zip(VARIANTS,("Original","Before","After"),strict=True))
BASIC = ["all","skip_U","skip_N","just_U","just_N","neither","skip_E","skip_role","skip_P"]
Q4 = ["all","all_135","all_N","all_rest","second","four","two_all",
      "two","two_skip","two_only","two_135","two_N","two_rest","at_E","at_U",
      "at_role","at_P","at_63","at_86","mlp_all","mlp_N","mlp_rest","give",
      "give_mlp","lose","save","lose_mlp","save_mlp"]
REQUESTS = list(map(list,sample("test")))
N = np.array(REQUESTS)[:,0]


def count(x):
    return int(x.sum())


def contrast(x,y,mask):
    a,b = x[mask],y[mask]
    left,g = np.unique(N[mask],return_inverse=True)
    out = dict(gain=count(a&~b),loss=count(~a&b),both=count(a&b),n=len(a),left=len(left))
    if not len(left):
        return dict(out,pp=None,low=None,high=None)
    delta = np.bincount(g,weights=a.astype(int)-b)
    den = np.bincount(g)
    j = np.random.default_rng(493208).integers(len(left),size=(10000,len(left)))
    boot = 100*delta[j].sum(1)/den[j].sum(1)
    lo,hi = np.quantile(boot,[.025,.975])
    return dict(out,pp=100*float(delta.sum())/len(a),low=float(lo),high=float(hi))


def validate(key,v):
    with gzip.open(DATA/("newline_"+key+"_"+v+".json.gz")) as f:
        obj = json.load(f)
    sig = obj["template"]
    assert sig["digest"]==TEMPLATES[key] and sig["options"]==dict(enable_thinking=False,
            add_generation_prompt=True,**({"reasoning_effort":"off"} if key=="q4" else {}))
    assert obj["pairs"]==REQUESTS and obj["turns"]==items(key,v,REQUESTS)
    assert obj["key"]==key and obj["variant"]==v and obj["site"]==SITES[key][0]
    meta = obj["meta"]
    assert (meta["name"],meta["revision"])==MODELS[key] and meta["digits"]==layout(key)[3]
    assert obj["spec"]==plan(key,v)
    names = obj["spec"]["names"]
    p = coordinates(key,v)
    if v!="original":
        assert p["U"]==coordinates(key,"original")["N"]
    if v=="after":
        assert p["U"]-p["R"]==6
    saved = np.array(meta["digits"]+[layout(key)[4]])
    parts = obj["parts"]
    assert len(parts)*obj["bs"]==len(REQUESTS)
    for part in parts:
        assert len(part["ids"])==len(names) and all(len(x)==obj["bs"] for x in part["ids"])
    ids,scores = [np.concatenate([np.asarray(r[t]) for r in parts],axis=1) for t in ["ids","scores"]]
    assert ids.shape==(len(names),200,4) and scores.shape==ids.shape+(11,) and np.isfinite(scores).all()
    order = np.argsort(saved)
    known = np.isin(ids,saved)
    winner = saved[order][scores[...,order].argmax(-1)]
    assert np.array_equal(ids[known],winner[known])
    ids = dict(zip(names,ids,strict=True))
    scores = dict(zip(names,scores,strict=True))
    for d in (ids,scores):
        assert np.array_equal(d["plain"],d["empty"])
        assert np.array_equal(d["plain"][:,0],d["clean"][:,0])
    result = dict(indices=p)
    if key=="q4":
        indices,weights = [np.concatenate([np.array(r["route"][k]) for r in parts],axis=1)
                           for k in ("indices","weights")]
        size = p["P"]+4-p["E"]
        assert indices.shape==weights.shape and weights.shape[:3]==(4,200,size)
        assert np.isfinite(weights).all() and weights.min()>=0
        assert (np.diff(np.sort(indices,axis=-1),axis=-1)>0).all()
        positions = np.arange(p["E"],p["P"]+4)
        # If the expert is absent at a position, replacing its input there
        # cannot change any prediction. Changes after P cannot change digit one.
        for name,(a,_,idx,pos) in EXPERT.items():
            if idx is None:
                continue
            use = (indices[ANCHORS.index(a)]==idx).any(-1)
            if pos=="rest":
                use[:,positions==p["N"]] = False
            elif pos!="all":
                use[:,positions!=p[pos]] = False
            if name=="sham":
                use[:] = False
            for j in range(4):
                off = ~use[:,positions<=p["P"]+j].any(1)
                for d in (ids,scores):
                    assert np.array_equal(d[a][off,j],d[name][off,j]),(key,v,name,j)
        result["router"] = {}
        for i,a in enumerate(ANCHORS):
            result["router"][a] = {}
            for pos in ["E","U","role","N","P"]:
                q = p[pos]-p["E"]
                counts = {}
                for idx in (63,86,135):
                    mask = indices[i,:,q]==idx
                    counts[str(idx)] = dict(active=count(mask.any(-1)),weight=float(
                        (mask*weights[i,:,q]).sum(-1).mean()))
                result["router"][a][pos] = counts
    else:
        assert all(x["route"] is None for x in parts)
    goal,base = [np.array([r[t] for r in obj["turns"]]) for t in ["goal","base"]]
    assert (goal[:,0]!=base[:,0]).all()
    exact = {k:(a==goal).all(1) for k,a in ids.items()}
    first = {k:a[:,0]==goal[:,0] for k,a in ids.items()}
    old = (ids["clean"]==base).all(1)
    ok = old&exact["target"]
    result["base"] = count(old)
    result["target"] = count(exact["target"])
    if v=="original":
        past = earlier(key,"test")
        assert past["pairs"]==obj["pairs"] and past["turns"]==obj["turns"]
        prev = {k:np.asarray(y) for k,y in past["ids"].items()}
        then = (prev["clean"]==base).all(1)&(prev["target"]==goal).all(1)
        gap = dict(old=count(then),new=count(ok),eligibility=count(then!=ok))
        for k,y in (("clean",base),("target",goal)):
            gap[k] = dict(sequence=count((ids[k]!=prev[k]).any(1)),
                          correct=count((ids[k]==y).all(1)!=(prev[k]==y).all(1)))
        pairs = dict(all="v"+str(obj["site"]),skip_N="pos_skip"+str(p["N"]),
                     skip_U="pos_skip"+str(p["U"]),just_N="pos_at"+str(p["N"]),
                     just_U="pos_at"+str(p["U"]))
        if key=="q4":
            pairs.update(two_all="both",four="four")
        for k,t in pairs.items():
            earlier_exact = (prev[t]==goal).all(1)
            gap[k] = dict(old=count(earlier_exact),new=count(exact[k]),changed=count(earlier_exact!=exact[k]))
        result["comparison"] = gap
    return result,ok,exact,first


def analyze(key):
    panels = {v:validate(key,v) for v in VARIANTS}
    common = np.logical_and.reduce([x[1] for x in panels.values()])
    data = {}
    for v,(result,ok,exact,first) in panels.items():
        data[v] = result
        for group,m in dict(raw=np.ones(len(ok),bool),eligible=ok,common=common).items():
            scores = dict(n=count(m),left=len(set(N[m])),branches={})
            for k,x in exact.items():
                ref = (EXPERT[k][0] if key=="q4" and k in EXPERT else
                       "two" if k in ("two_skip","two_only") else "all")
                scores["branches"][k] = dict(first=count(m&first[k]),exact=count(m&x),reference=ref,
                    gain=count(m&x&~exact[ref]),loss=count(m&~x&exact[ref]))
            scores["omit"] = contrast(exact["skip_U"],exact["skip_N"],m)
            scores["obey"] = contrast(exact["just_N"],exact["just_U"],m)
            if key=="q4":
                for a,b in (("two","two_N"),("two","two_skip"),("two","lose"),
                            ("save","two_skip"),("two","lose_mlp"),("save_mlp","two_skip")):
                    scores[a+"-"+b] = contrast(exact[a],exact[b],m)
            result[group] = scores
        q = result["eligible"]
        print(key,v,q["n"],{k:q["branches"][k]["exact"] for k in BASIC},flush=True)
        if key=="q4":
            print("Expert",{k:q["branches"][k]["exact"] for k in Q4},flush=True)
    return data


def table(tag,rows):
    p = ROOT.parent/"tables"/("newline_"+tag+".tex")
    p.write_text("".join(" & ".join(map(str,row))+" "+chr(92)*2+"\n" for row in rows))


def stats(c):
    return [c["gain"],c["loss"],*[f'{c[k]:.1f}' if c[k] is not None else "--" for k in ("pp","low","high")]]


def render(data):
    primary,matched,layouts = [],[],[]
    for key,z in data.items():
        d = z["original"]["comparison"]
        layouts.append([LABELS[key],d["old"],d["new"],d["eligibility"],
                        *[d[a][t] for a in ("all","skip_U","skip_N","just_N") for t in ("old","new","changed")]])
        for v,r in z.items():
            for subset,title in [("raw","All"),("eligible","Clean")]:
                q = r[subset]
                primary.append([LABELS[key],PROMPT[v],title,q["n"],q["left"],
                                *[q["branches"][k]["exact"] for k in BASIC]])
            q = r["common"]
            matched.append([LABELS[key],PROMPT[v],q["n"],q["left"],
                            *[q["branches"][k]["exact"] for k in BASIC[:5]],*stats(q["omit"])])
    table("main",primary)
    table("common",matched)
    table("layout",layouts)
    if "q4" not in data:
        return
    z = data["q4"]
    rows,route,effects = [],[],[]
    for a in Q4:
        out = [a.replace("_"," ")]
        for v in VARIANTS:
            b = z[v]["eligible"]["branches"][a]
            out.extend([b[k] for k in ("first","exact","gain","loss")])
        rows.append(out)
    for v,r in z.items():
        for anchor in ANCHORS:
            out = [PROMPT[v],anchor.replace("_"," ")]
            for pos in ["E","U","role","N","P"]:
                b = r["router"][anchor][pos]["135"]
                out.extend([b["active"],f'{b["weight"]:.3f}'])
            out.extend([r["router"][anchor]["N"][str(q)]["active"] for q in (63,86)])
            route.append(out)
        for tag in ("two-two_N","two-two_skip","two-lose","save-two_skip","two-lose_mlp","save_mlp-two_skip"):
            effects.append([PROMPT[v],tag.replace("_"," ").replace("-"," vs "),r["common"]["n"],*stats(r["common"][tag])])
    table("expert",rows)
    table("route",route)
    table("changes",effects)


def main(partial=False):
    keys = [k for k in CHAT if not partial or (DATA/("newline_"+k+"_after.json.gz")).is_file()]
    assert keys
    data = {k:analyze(k) for k in keys}
    render(data)
    (ROOT/"newline.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

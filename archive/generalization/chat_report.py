"""Check the assistant-turn observations, rerank sites and tabulate query controls."""
import json
import sys

import numpy as np

from chat_plan import (CHAT, DATA, ROOT, SITES, BITS, TEMPLATES, NAMES, MODELS, INSTRUCTION,
                       branches, label, locations, layout, windows, read, sample, turns)
from scoring import Scores


def count(x):
    return int(np.sum(x))


def paired(n,ok,answers):
    if not ok.any():
        return {}
    u,ix = np.unique(n[ok],return_inverse=True)
    bs = np.bincount(ix)
    draw = np.random.default_rng(88734).multinomial(len(u),np.ones(len(u))/len(u),10000)
    weights = draw/(draw@bs)[:,None]
    contrast = {}
    pairs = [
        ("ETPD","P"),("ETPD","PD"),("ETPD","ETP"),("ETP","P"),
        ("ET","P"),("ETPD","TD"),("ETPD","EPD"),("ETPD","ETD"),
        ("ETPD","TPD"),("ETPD","ET"),("PD","P"),("P","empty")
    ]
    pairs += [("ETPD",k[4:]) for k in answers if k.startswith("pos_skip")]
    for t,s in pairs:
        a,b = (answers["pos_"+k][ok] for k in (t,s))
        gap = a.astype(int)-b
        lo,hi = np.percentile(100*(weights@np.bincount(ix,weights=gap)),[2.5,97.5])
        contrast[t+"_"+s] = dict(gain=count(gap==1),loss=count(gap==-1),points=100*float(gap.mean()),
                                  low=float(lo),high=float(hi))
    return contrast


def evaluate(key,split):
    obj = read(key,split)
    rows = list(map(list,sample(split)))
    site,team = SITES[key]
    assert obj["key"]==key and obj["split"]==split and obj["pairs"]==rows
    assert obj["turns"]==turns(key,rows)
    r,p,positions = windows(key)
    meta = obj["meta"]
    assert (meta["name"],meta["revision"])==MODELS[key] and meta["prefix"]==INSTRUCTION
    assert meta["digits"]==layout(key)[3] and meta["turn_stop"]==layout(key)[-1]
    assert not obj["template"]["options"]["enable_thinking"] and obj["template"]["options"]["add_generation_prompt"]
    assert obj["template"]["sha256"]==TEMPLATES[key]
    assert meta["layers"][site]!="linear_attention"
    assert len(meta["layers"])==len(obj["heads"])
    plans = branches(key,len(obj["heads"]),obj["heads"][site])
    assert obj["plans"]==json.loads(json.dumps({k:[vars(q) for q in ops] for k,ops in plans.items()}))
    assert set(obj["ids"])==set(obj["digit_logits"])==set(plans)|{"reference","target","clean"}
    # Reuse the primary panel's selector with the terminal token of the chat turn.
    scores = Scores({**obj,"meta":{**meta,"nl":[meta["turn_stop"]]}})
    assert scores.native_first.all()
    ids = {k:np.array(y) for k,y in obj["ids"].items()}
    logits = {k:np.array(y) for k,y in obj["digit_logits"].items()}
    digits = np.asarray(meta["digits"])
    order = digits.argsort()
    for k,q in ids.items():
        a = logits[k]
        assert q.shape==(len(rows),4) and a.shape==(len(rows),10) and np.isfinite(a).all()
        ix = np.isin(q[:,0],digits)
        # Ties in full-vocabulary decoding favor the smallest token ID.
        assert np.array_equal(q[ix,0],digits[order][a[ix][:,order].argmax(1)])
    for k,t in [("reference","identity"),("reference","sham"),("reference","pos_empty"),
                ("target","both_inputs" if key=="q4" else "R0"),("pos_ETPD","v"+str(site))]:
        assert np.array_equal(ids[k],ids[t]) and np.array_equal(logits[k],logits[t])
    for k in ("clean","pos_D"):
        assert np.array_equal(ids[k][:,0],ids["reference"][:,0])
    # Changing the value only on later answer queries cannot affect the first token.
    for mask in range(8):
        q = "pos_"+label(mask)
        qd = "pos_"+label(mask+8)
        assert np.array_equal(ids[q][:,0],ids[qd][:,0])
        assert np.array_equal(logits[q],logits[qd])
    no_stop = {k:np.all(seq[:,:3]==scores.goal[:,:3],1) for k,seq in ids.items()}
    ok3 = np.all(ids["clean"][:,:3]==scores.base[:,:3],1)&no_stop["target"]
    # The chat scan omits the temporary residual arm used in the plain analysis.
    total = [scores.count("R"+str(i)) for i in range(scores.levels)]+[scores.count("reference")]
    chosen = dict(split=max(range(scores.levels),key=lambda i:total[i]-total[i+1]),
                  edge=max(range(scores.levels),key=lambda i:scores.rank("v"+str(i))))
    out = dict(n=len(rows),r=r,p=p,groups=positions,site=site,heads=obj["heads"],selected=chosen,
               baseline=count(scores.original),target=count(scores.hits["target"]),eligible=count(scores.ok),
               baseline3=count(np.all(ids["clean"][:,:3]==scores.base[:,:3],1)),target3=count(no_stop["target"]),
               eligible3=count(ok3),template=obj["template"],scores={})
    for k in plans.keys()|{"reference","target"}:
        m = scores.ok
        out["scores"][k] = dict(match=count(scores.hits[k]&m),raw=count(scores.hits[k]),
                digits=count(no_stop[k]&ok3),digits_raw=count(no_stop[k]),first=count(scores.first[k]&m),
                first_raw=count(scores.first[k]),margin=float(scores.rank(k)[1]))
    out["scores"] = {k:out["scores"][k] for k in sorted(out["scores"])}
    if key=="q4":
        out["embedding"] = dict(scores_changed=count((logits["R0"]!=logits["target"]).any(1)),
                                ids_changed=count((ids["R0"]!=ids["target"]).any(1)))
        out["shared"] = {arm:count(scores.ok&scores.hits["v27"]&scores.hits[arm])
                         for arm in ("pos_skip32","pos_at32","four")}
        out["both_all"] = count(scores.ok&scores.hits["both"]&scores.hits["all"])
    out["paired"] = {name:paired(scores.n,mask,scores.hits) for name,mask in
                     (("all",np.ones(len(rows),bool)),("eligible",scores.ok))}
    print(key,split,out["eligible"],out["eligible3"],out["selected"],{k:out["scores"][k]["match"]
          for k in ["pair","v"+str(site),"pos_E","pos_T","pos_P","pos_ET","pos_ETP","pos_PD","all"]})
    return out


def write(name,rows):
    p = ROOT.parent/"tables"/("chat_"+name+".tex")
    p.write_text("".join(" & ".join(map(str,x))+r" \\"+"\n" for x in rows))


def render(result):
    summary,depth,heads,timing,changes,controls = [],[],[],[],[],[]
    for key,panels in result.items():
        site,pair = SITES[key]
        if "test" not in panels:
            continue
        dev,test = panels["dev"],panels["test"]
        assert dev["heads"]==test["heads"] and dev["template"]==test["template"]
        tag = NAMES[key]
        for split,data in panels.items():
            z = data["scores"]
            name = "Dev." if split=="dev" else "Test"
            summary.append([tag,name,*[data[k] for k in ("n","baseline3","target3","eligible3","baseline","target","eligible")],
                            site,data["selected"]["split"],data["selected"]["edge"],z["v"+str(site)]["match"],
                            z["v"+str(dev["selected"]["edge"])]["match"],z["all"]["match"]])
        def outcomes(k):
            return [v[k][t] for v in (dev["scores"],test["scores"]) for t in ("raw","match","first")]
        for i in range(len(dev["heads"])):
            depth.append([i,*outcomes("R"+str(i)),*outcomes("v"+str(i))])
        write("depth_"+key,depth)
        depth = []
        z = test["scores"]
        for i in range(test["heads"][site]):
            heads.append([tag,i,*outcomes("h"+str(i))])
        for k in ["v"+str(site),"pair","rest","all"]+(["four","v31","both","R0","ngram","both_inputs"] if key=="q4" else []):
            controls.append([tag,"inputs" if k=="both_inputs" else k,*outcomes(k),z[k]["digits_raw"],z[k]["digits"]])
        for k in locations(key):
            u = "pos_"+k
            timing.append([tag,k,*outcomes(u),z[u]["digits_raw"],z[u]["digits"]])
        write("time_"+key,timing)
        timing = []
        for keydiff,v in test["paired"]["all"].items():
            if "skip" in keydiff:
                continue
            ss = test["paired"]["eligible"].get(keydiff)
            def vals(x):
                if not x:return ["--"]*5
                return [x["gain"],x["loss"],*[f'{x[t]:.1f}' for t in ("points","low","high")]]
            changes.append([tag,*keydiff.split("_"),*vals(v),*vals(ss)])
    for k,y in dict(summary=summary,heads=heads,changes=changes,controls=controls).items():
        write(k,y)


def main(partial=False):
    result = {}
    for key in CHAT:
        if partial and not (DATA/f"chat_{key}_dev.json.gz").is_file():
            continue
        result[key] = {s:evaluate(key,s) for s in ("dev","test")
                       if not partial or (DATA/f"chat_{key}_{s}.json.gz").is_file()}
    assert result
    render(result)
    (ROOT/"chat.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

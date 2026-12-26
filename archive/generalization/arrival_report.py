"""Check prompt identities, causal endpoints, head selection and transfer of terms."""
import json
import sys
import numpy as np
from arrival_plan import (BASE, DATA, HEAD, MODES, PAIRS, PREFIX, QUESTIONS, ROOT, SITES, answers, arms,
                          choose, read, request, rows, short, terms)
from checkpoints import MODELS


def tokens(text):
    idx = {"(":7, "*":9, "+":10, "=":28, "#":7257, "\n":198}
    return [int(v)+15 if v.isdigit() else idx[v] for v in text.replace(")+","#")]


def check_inputs(raw):
    meta = raw["meta"]
    assert (meta["name"],meta["revision"])==MODELS["q25"]
    assert meta["digits"]==list(range(15,25)) and meta["nl"]==[198] and not meta["bos"]
    assert meta["prefix"]==PREFIX and meta["heads"]==len(HEAD)
    for group,row in zip(raw["tokens"],raw["rows"],strict=True):
        for prompt,(q,r) in zip(group,QUESTIONS,strict=True):
            b,s,t,a,y = request(row,raw["task"],q,r)
            def enc(v,target=y):
                return tokens(PREFIX+v)+tokens(str(target)+"\n")[:2]
            assert prompt==[enc(b),enc(s),enc(b),enc(b,a),enc(s,a),enc(t),enc(b),enc(b)]
            # Check the literal result by computing from individual tokens.
            for expr,val in [(b,a),(s,a),(t,y)]:
                j,k,c = [int(expr[i]) for i in [1,3,6]]
                assert (j*k if expr[2]=="*" else j+k)+c==val


def score(mode,task,selection):
    raw = read(mode,task)
    assert (raw["mode"],raw["task"],raw["block"],raw["key"])==(mode,task,SITES[task],"q25")
    panel = rows(mode)
    assert panel==raw["rows"]
    chosen = selection if mode!="screen" else None
    assert chosen==raw["selected"] and raw["arms"]==arms(task,chosen)
    check_inputs(raw)
    hit,strict = answers(raw)
    x = np.array(raw["ids"])
    z = np.array(raw["scores"])
    assert z.shape==x.shape+(11,) and np.isfinite(z).all()
    lut = np.array(raw["meta"]["digits"]+raw["meta"]["nl"])
    valid = np.isin(x,lut)
    assert np.array_equal(x[valid],lut[z.argmax(-1)][valid])
    pairs = [("base","none"),("forced","both"),("late","after")]
    if task=="inner":
        pairs.append(("early","forced"))
    for a in (x,z):
        b = dict(zip(raw["names"],a,strict=True))
        for k,t in pairs:
            assert np.array_equal(b[k],b[t])
        for k,t in [("original","base"),("alt","source"),("base","to_D")]:
            assert np.array_equal(b[k][:,:,0],b[t][:,:,0])
        for name,(heads,sites,keep) in raw["arms"].items():
            if sites.endswith("D") and len(sites)>1 and len(heads)==len(HEAD) and not keep:
                assert np.array_equal(b[name][:,:,0],b["to_"+sites[:-1]][:,:,0])
    # Original and alt have different supplied histories, so omit them from
    # transfer metrics. The strict indicator has already used those histories.
    for name in ("original","alt"):
        del hit[name]
    expected = np.array([[request(row,task,q,r)[-1] for q,r in QUESTIONS] for row in panel])
    f = np.where(expected<10,expected,expected//10)+15
    p = np.array([list(terms(x)) for x in panel])
    groups = [tuple(sorted(v[:2])) for v in p.tolist()]
    out = dict(panels={})
    for title,mask in [("all",np.ones(len(panel),bool)),("strict",strict)]:
        t = out["panels"][title] = dict(n=int(mask.sum()),pairs=len({g for g,m in zip(groups,mask) if m}),
                                        counts={})
        for name,y in hit.items():
            q = y[mask]
            full = q.all(1)
            early = hit["early"][mask].all(1)
            allheads = hit["all"][mask].all(1)
            first = (x[raw["names"].index(name),:,:,0]==f)[mask]
            t["counts"][name] = dict(first=int(first.sum()),four_first=int(first.all(1).sum()),
                steps=int(q.sum()),four=int(full.sum()),forward=int(q[:,::2].all(1).sum()),
                reverse=int(q[:,1::2].all(1).sum()),product=int(q[:,:2].all(1).sum()),sum=int(q[:,2:].all(1).sum()),
                shared_early=int((early&full).sum()),shared_all=int((allheads&full).sum()),
                term_pairs=len({g for g,b in zip(groups,mask&y.all(1)) if b}))
    if mode=="screen":
        best = selection[task]
        for kind,hs in [("single",[[j] for j in HEAD]),("pair",PAIRS)]:
            ss = [out["panels"]["all"]["counts"][short(h)] for h in hs]
            scores = [(v["four"],v["steps"]) for v in ss]
            idx = scores.index(max(scores))
            assert list(hs[idx])==best[kind]
            out[kind] = dict(top=int(scores[idx][0]),tie_four=sum(z[0]==scores[idx][0] for z in scores),
                             tied=scores.count(scores[idx]),range=sorted({z[0] for z in scores}))
    keys = ["early","forced","late","all","base","literal",short(selection[task]["single"])]
    if mode=="screen":
        keys += [short(selection[task]["pair"])]
    else:
        keys += [k+"_"+v for k in SITES for v in ["pair","minus"]]
    print(mode,task,{k:[v["n"],{n:v["counts"][n]["four"] for n in keys}] for k,v in out["panels"].items()})
    return out,hit,strict


def write(name,items):
    f = ROOT.parent/"tables"/("arrival_"+name+".tex")
    f.write_text("".join(" & ".join(map(str,v))+r" \\"+"\n" for v in items))


def render(data):
    screen,sites,selected = [],[],[]
    for task in SITES:
        spec = data["selection"][task]
        row = data["screen"][task]["panels"]
        for i in HEAD:
            codes = [k+short([i]) for k in ("","lose_","with_","with_lose_")]
            screen.append([task.title(),i,*[r["counts"][code][key] for code in codes
                           for r,key in [(row["all"],"steps"),(row["all"],"four"),(row["strict"],"four")]]])
        for mode in MODES:
            if mode not in data:
                continue
            r = data[mode][task]["panels"]
            if mode!="screen":
                names = ["early","late","all",short(spec["single"]),task+"_pair",task+"_minus",
                         ("outer" if task=="inner" else "inner")+"_pair"]
                def show(k):
                    h = k.split("_")[0]
                    if h in SITES:
                        return ("Omit " if k.endswith("minus") else "")+short(data["selection"][h]["pair"]).replace("_",",")
                    return k.title() if not k.startswith("H") else k
                for name in names:
                    s = r["all"]["counts"][name]
                    a = r["strict"]["counts"][name]
                    selected.append([mode.title(),task.title(),show(name),r["all"]["n"],
                          *[s[k] for k in ("steps","forward","reverse","four","term_pairs","shared_early","shared_all")],
                          r["strict"]["n"],a["four"]])
            if mode!="replay":
                keys = ["base","literal","early","late","forced","all"]
                keys += [k for k in r["all"]["counts"] if k.startswith("to_")]
                for name in keys:
                    s = r["all"]["counts"][name]
                    u = r["strict"]["counts"][name]
                    sites.append([mode.title(),task.title(),name[3:] if name.startswith("to_") else name.title(),
                             r["all"]["n"],*[s[k] for k in ("steps","product","sum","forward","reverse","four")],
                             r["strict"]["n"],u["four"]])
    write("heads",screen)
    write("positions",sites)
    write("selected",selected)


def main(partial=False):
    selection = choose()
    print("selection",selection)
    data = dict(selection=selection)
    reference = {}
    for mode in MODES:
        if partial and any(not (DATA/f"arrival_{mode}_{task}.json.gz").is_file() for task in SITES):
            continue
        data[mode] = {}
        masks = []
        for task in SITES:
            d,hit,strict = score(mode,task,selection)
            data[mode][task] = d
            masks.append(strict)
            if mode=="screen":
                reference[task] = hit
            if mode=="replay":
                d["changed"] = {k:int((v!=reference[task][k]).sum()) for k,v in hit.items() if k in reference[task]}
                for site in SITES:
                    a = hit[site+"_pair"]
                    b = reference[task][short(selection[site]["pair"])]
                    d["changed"][site+"_pair"] = int((a!=b).sum())
                print("changed between layouts",task,sum(d["changed"].values()))
        data[mode]["strict_change"] = int((masks[0]!=masks[1]).sum())
    render(data)
    (ROOT/"arrival.json").write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

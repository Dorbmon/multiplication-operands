"""Score complementary swaps of two terms with the answer fixed."""
import gzip
import json
import sys

import numpy as np

from cuts_plan import (BASE, BITS, DATA, DONORS, KEYS, LEVELS, PREFIX, ROOT, SELECT,
                       cases, direct, label, names, origin, tasks, words)
from checkpoints import MODELS


def score(key):
    obs = json.loads(gzip.decompress((DATA/("cuts_"+key+".json.gz")).read_bytes()))
    reference = json.loads(gzip.decompress((DATA/("subtotal_"+key+".json.gz")).read_bytes()))
    assert obs["rows"]==cases() and obs["key"]==key and obs["bits"]==BITS and obs["names"]==names()
    meta = obs["meta"]
    assert meta==reference["meta"] and meta["prefix"]==PREFIX
    assert (meta["name"],meta["revision"])==MODELS[key]
    digits = np.array(meta["digits"]+meta["nl"])
    prompts = np.array(obs["tokens"])
    assert prompts.shape[:2]==(186,len(BASE))
    assert (prompts[:,:,:-7]==prompts[0,0,:-7]).all()
    for q,item in zip(prompts,cases(),strict=True):
        for seq,t in zip(q,words(item),strict=True):
            assert np.array_equal(seq[[-6,-4,-2]],digits[[int(t[1]),int(t[3]),int(t[6])]])
    assert list(map(int,obs["results"]))==LEVELS
    ids,z = [np.stack([np.array(obj[k]) for obj in obs["results"].values()]) for k in ("ids","scores")]
    assert ids.shape==(25,len(names()),186,3) and z.shape==ids.shape+(11,) and np.isfinite(z).all()
    valid = np.isin(ids,digits)
    assert np.array_equal(ids[valid],digits[z.argmax(-1)][valid])
    for d in (ids,z):
        assert np.all(d[:,:len(BASE)]==d[0,:len(BASE)])
        values = dict(zip(names(),d.swapaxes(0,1)))
        for q,t in tasks():
            y = values[q+"_"+label(t)]
            assert np.array_equal(y[0],values[direct(q,t)][0])
            assert np.array_equal(y[:,:,0],values[q+"_"+label(t^8)][:,:,0])
            assert np.array_equal(y[-1],values[q+"_"+label(t&12)][-1])
            if t in (0,15):
                assert np.array_equal(y,values[BASE[origin(q,t)]])
    raw = (ids[...,None]==digits).argmax(-1)
    num = np.full(ids.shape[:-1],-1)
    for length in [1,2]:
        ok = np.isin(ids[...,:length],digits[:10]).all(-1)&(ids[...,length]==digits[10])&(raw[...,0]!=0)
        num[ok] = raw[...,:length][ok]@(10**np.arange(length-1,-1,-1))
    answers = dict(zip(names(),num.swapaxes(0,1)))
    initial = dict(zip(names(),ids[...,0].swapaxes(0,1)))
    a,b,c,e,f,u,v,g = np.array(cases()).T
    base,high,low = a*b+c,e*f+c,a*b+g
    assert np.all((base!=high)&(high!=low)&(low!=base))
    assert np.array_equal(e*f,u+v)
    truth = dict(zip(BASE,[base,base,base,high,high,low]))
    native = {k:answers[k][0]==y for k,y in truth.items()}
    strict = np.logical_and.reduce(list(native.values()))
    first = lambda z:np.where(z<10,z,z//10)
    panels = dict(all=np.ones(186,bool),strict=strict,change=first(high)!=first(low),
                  different=strict&(first(high)!=first(low)),same=strict&(first(high)==first(low)))
    status = {k:int(v.sum()) for k,v in native.items()}
    old = reference["predictions"]["direct"]["ids"]
    diff = {k:int(np.sum(np.any(ids[0,BASE.index(k)]!=np.array(old)[j],axis=1)))
            for j,k in enumerate(["base","mul","add","p","s"])}
    out = dict(ordinary=status,disagreements=diff,panels={})
    for title,mask in panels.items():
        group = out["panels"][title] = dict(n=int(mask.sum()),counts={})
        def count(x):
            return x[:,mask].sum(1).tolist()
        for i in SELECT:
            a0,a1 = [answers[q+"_"+label(i)] for q in DONORS]
            b0,b1 = [answers[q+"_"+label(15-i)] for q in DONORS]
            forward = (a0==high)&(a1==high)
            backward = (b0==low)&(b1==low)
            keep = (a0==low)&(a1==low)
            reverse = (b0==high)&(b1==high)
            initial_inner = np.logical_and.reduce([
                initial[q+"_"+label(j)]==digits[first(target)]
                for q in DONORS for j,target in ((i,high),(15-i,low))])
            assert not np.any(forward&backward&~initial_inner)
            indicators = dict(q_p=a0==high,q_s=a1==high,q_forward=forward,q_reverse=backward,
                   inner=forward&backward,initial=initial_inner,outer=keep&reverse,p_forward=keep,p_reverse=reverse,
                   old=(a0==base)&(a1==base)&(b0==base)&(b1==base),
                   mul=(a0==high)&(b0==low),add=(a1==high)&(b1==low))
            if i in (1,4):
                # For the sum donor, suppose the operation follows E and the arguments I.
                yf,yr = (u*v+c,a+b+g) if i==1 else (a+b+c,u*v+g)
                indicates = [a1==yf,b1==yr]
                indicators.update(op_forward=indicates[0],op_reverse=indicates[1],
                                  operation=indicates[0]&indicates[1])
            assert np.max(sum(indicators[k].astype(int) for k in ["old","inner","outer"]))<=1
            group["counts"][label(i)] = {k:count(y) for k,y in indicators.items()}
        if title=="strict":
            counts = group["counts"]
            assert counts["I"]["inner"][0]==counts["R"]["outer"][0]==counts["ED"]["old"][0]==int(mask.sum())
            assert counts["ED"]["old"][-1]==int(mask.sum())
            print(key,title,group["n"],status,"layout",diff)
            for name in ["I","R","E","D","ED"]:
                print(name,{k:[int(np.argmax(counts[name][k])),max(counts[name][k])] for k in
                            ["inner","outer","q_forward","q_reverse","mul","add"]})
    return out


def render(data):
    endpoints,other,first,operators = [],[],[],[]
    switches = [[i] for i in LEVELS]
    for key,item in data.items():
        model = "2.5" if key=="q25" else "3.5"
        endpoints.append([model,*item["ordinary"].values(),*[item["panels"][t]["n"] for t in
                         ("strict","change","different","same")],*item["disagreements"].values()])
        for tag,group in item["panels"].items():
            counts = group["counts"]
            if tag=="all":
                for i in LEVELS:
                    switches[i].extend(counts[k][arm][i] for k in ("I","E") for arm in
                                       ("op_forward","op_reverse","operation"))
            if tag in ("all","strict","different"):
                j = 15 if key=="q25" else 13
                for i in (j-1,j,j+1):
                    operators.append([model,tag.title(),group["n"],i,*[
                        counts[s][k][i] for s in ("I","E","IE") for k in ("mul","add","inner")]])
            if tag in ("strict","different"):
                # The I+E observation motivated a comparison at the two transitions.
                for j in ([14,15,16,17] if key=="q25" else [12,13,14,15,16]):
                    first.append([model,tag.title(),group["n"],j,*[
                        counts[e][metric][j] for e in ("I","E","IE","ID")
                        for metric in ("initial","inner")]])
            if tag in ("all","strict"):
                table = []
                for j in LEVELS:
                    table.append([j,*[counts[label(i)][k][j] for i in SELECT for k in ("inner","outer")],
                                  *[counts["ED"][k][j] for k in ("q_forward","q_reverse","old")]])
                write(key+"_"+tag,table)
            for s in ["E","D","ED"]:
                numbers = counts[s]
                best = [j for k in ("q_forward","q_reverse","p_forward","p_reverse","inner","outer")
                        for j in (int(np.argmax(numbers[k])),max(numbers[k]))]
                other.append([model,tag.title(),group["n"],s,*best])
    write("endpoints",endpoints)
    write("best",other)
    write("initial",first)
    write("operations",operators)
    write("switch",switches)


def write(key,rows):
    path = ROOT.parent/"tables"/("cuts_"+key+".tex")
    path.write_text("".join(" & ".join(map(str,x))+r" \\"+"\n" for x in rows))


def main(partial=False):
    out = {k:score(k) for k in KEYS if not partial or (DATA/("cuts_"+k+".json.gz")).is_file()}
    assert out
    render(out)
    (ROOT/"cuts.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

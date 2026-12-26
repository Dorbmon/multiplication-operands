"""Score the natural and edited answers under the same activation bounds."""
import base64
import gzip
import json
import sys

import numpy as np

from ranges_plan import (BRANCHES, EDITS, GAIN, LEVELS, TAGS, calibration, cases,
                         prefix, selected)
from follow_report import token, interval
from settings import HERE, ROOT, DATA, snapshot, trial


def validate(tag):
    obj = snapshot("ranges_"+tag)
    assert obj["meta"]==trial(tag)["meta"] and obj["prefix"]==prefix(tag)
    assert obj["cases"]==cases() and obj["tag"]==tag and obj["selected"]==selected()
    assert obj["branches"]==list(BRANCHES) and obj["gain"]==GAIN and obj["edits"]==list(EDITS)
    c = obj["calibration"]
    assert c["shape"]==[2,4,8,4864] and c["rows"]==calibration()
    assert len(bytes.fromhex(c["sha256"]))==32 and np.shape(c["ids"])==(208,4)
    raw = np.frombuffer(base64.b64decode(c["bounds"],validate=True),dtype="<u2")
    limits = (raw.astype("<u4")<<16).view("<f4").reshape(c["shape"])
    assert np.isfinite(limits).all() and np.all(limits[0]<=limits[1])
    k,n,bs = 1+4*len(EDITS),len(obj["cases"]),obj["bs"]
    stat = []
    for j,z in enumerate(obj["data"]):
        size = z["size"]
        assert size==min(bs,n-j*bs)>0 and np.shape(z["ids"])==(k,size,4)
        a = np.frombuffer(base64.b64decode(z["stats"],validate=True),dtype="<f4")
        stat.append(a.reshape(4,8,4,size,3))
    stats = np.concatenate(stat,3).astype(float)
    assert stats.shape==(4,8,4,n,3) and np.isfinite(stats).all() and np.all(stats>=0.)
    assert np.all(stats[...,0]<=4864) and np.all(stats[...,0]%1==0)
    assert np.all((stats[...,0]==0)==(stats[...,1]==0)) and np.all(stats[...,2]>0)
    ids,scores = [np.concatenate([z[t]for z in obj["data"]],1)for t in ("ids","scores")]
    assert ids.shape==(k,n,4) and scores.shape==ids.shape+(11,) and np.isfinite(scores).all()
    lut = np.array([*range(15,25),198])
    valid = np.isin(ids,lut)
    assert np.array_equal(lut[scores.argmax(-1)][valid],ids[valid])
    for x in (ids,scores):
        y = x[1:].reshape(4,len(EDITS),*x.shape[1:])
        assert np.array_equal(y[:,0],y[:,1])
        assert np.array_equal(y[:,0,:,0],y[:,EDITS.index("Later"),:,0])
        assert np.array_equal(y[:,EDITS.index("First"),:,0],y[:,EDITS.index("All"),:,0])
    by_arm = scores[1:].reshape(4,len(EDITS),n,4,11)
    return ids[0],ids[1:].reshape(4,len(EDITS),n,4),stats,by_arm[:,0]


def changes(a,b,n):
    return interval({"change":a.astype(int)-b.astype(int)},n)["change"]


def check_margins(first,raw,logits,n):
    """Exploratory. Use only the common correct histories in Four."""
    # The top prediction is correct in every branch here. Its nearest
    # saved competitor need not be the runner-up in the entire vocabulary.
    ordered = np.sort(logits,axis=-1)
    diff = ordered[...,-1]-ordered[...,-2]
    assert diff.shape==(4,len(n),4)
    index = EDITS.index("All")
    mean = {k:dict(first=float(x[:,0].mean()),min=float(x.min(1).mean()))
            for k,x in zip(BRANCHES,diff,strict=True)}
    panels = {}
    for name,a,b in [("H7 vs Pair",1,3),("H7 vs Gain",1,2),("Gain vs Pair",2,3)]:
        runs = panels[name] = {}
        thresholds = {"Everyone":np.ones(len(n),bool),"First":diff[a,:,0]>=diff[b,:,0],
                      "Weakest":diff[a].min(1)>=diff[b].min(1),"Every":(diff[a]>=diff[b]).all(1)}
        for panel,mask in thresholds.items():
            assert mask.any()
            item = runs[panel] = dict(n=int(mask.sum()),left=int(len(set(n[mask]))))
            for word,source in [("lead",first),("exact",raw)]:
                x,y = source[[a,b],index][:,mask]
                item[word] = dict(first=int(x.sum()),second=int(y.sum()),delta=changes(x,y,n[mask]))
    return dict(average=mean,panels=panels)


def evaluate(tag):
    base,edited,stats,logits = validate(tag)
    n,b,d = np.asarray(cases()).T
    hit = (edited==token(n*d)).all(-1)
    initial = edited[...,0]==token(n*d)[:,0]
    assert hit.shape==(4,len(EDITS),len(n))
    eligible = (base==token(n*b)).all(1)&hit[0,0]
    shared = eligible&hit[2,0]&hit[3,0]
    four = shared&hit[1,0]
    assert np.all(edited[:,0,four]==edited[0,0,four])
    assert np.all(edited[[0,2,3],0][:,shared]==edited[0,0,shared])
    all_rows = np.ones(len(n),bool)
    panels = dict(All=all_rows,Clean=eligible,Common=shared,Four=four)
    result = {}
    for panel,mask in panels.items():
        raw = hit[:,:,mask]
        out = result[panel] = dict(n=int(mask.sum()),left=int(len(set(n[mask]))),
                                   ordinary=int(eligible[mask].sum()),branches={},edits={})
        for j,key in enumerate(BRANCHES):
            branch = out["branches"][key] = {}
            for k,arm in enumerate(EDITS):
                branch[arm] = dict(exact=int(raw[j,k].sum()),lead=int(initial[j,k,mask].sum()),
                                   delta=changes(raw[j,k],raw[j,0],n[mask]))
        if panel in ("Common","Four"):
            for k,arm in enumerate(EDITS):
                out["edits"][arm] = {key:changes(raw[i,k],raw[j,k],n[mask])
                    for i,j,key in [(3,2,"pair_gain"),(3,0,"pair_goal"),(2,0,"gain_goal")]}
            out["excess"] = {}
            for j,key in enumerate(BRANCHES):
                if panel=="Common" and key=="H7":
                    continue
                sizes = out["excess"][key] = {}
                for where,s in [("All",stats),("E",stats[:1]),("H",stats[1:2]),
                                ("T",stats[2:3]),("U",stats[3:]),("M20",stats[:,4:5])]:
                    z = s[:,:,j][:,:,mask].reshape(-1,3)
                    sizes[where] = dict(count=float(z[:,0].mean()),
                                        percent=float(100*z[:,0].mean()/4864),
                                        norm=float(100*np.sqrt(z[:,1].sum()/z[:,2].sum())))
        print(tag,panel,out["n"],out["left"],"raw",raw[:,0].sum(1).tolist(),
              "clipped",raw[:,2].sum(1).tolist(),"wide",raw[:,-1].sum(1).tolist())
    print("Common, pair vs gain",result["Common"]["edits"]["All"]["pair_gain"])
    result["Four"]["margins"] = check_margins(initial[:,:,four],hit[:,:,four],logits[:,four],n[four])
    # Earlier gain experiments used the same questions with different
    # batch geometry. Count changes only over the four steps shared here.
    with gzip.open(ROOT/"links"/"data"/"gain.json.gz")as f:
        earlier = json.load(f)["test" if tag=="original" else "new"]
    assert earlier["cases"]==cases() and earlier["prefix"]==prefix(tag)
    layout = result["All"]["layout"] = {}
    for k,x in zip(("clean","target","H7","gain","pair"),[base,*edited[:,0]],strict=True):
        old = np.asarray(earlier["ids"][k])[:,:4]
        assert x.shape==old.shape
        goal = token(n*b if k=="clean"else n*d)
        now,then = [(a==goal).all(-1)for a in (x,old)]
        layout[k] = dict(changed=int((x!=old).any(1).sum()),gain=int((now&~then).sum()),
                         loss=int((then&~now).sum()),earlier=int(then.sum()))
    print("Changes compared with the gain runs",layout)
    return result


def table(key,rows):
    f = ROOT/"tables"/("ranges_"+key+".tex")
    f.write_text("".join(" & ".join(map(str,row))+r" \\"+"\n" for row in rows))


def render(data):
    total,conditions,comparisons,excursions,checks = [],[],[],[],[]
    for tag,study in data.items():
        t = "O" if tag=="original"else "F"
        for name,r in study.items():
            for k,y in r["branches"].items():
                e = y["All"]["delta"]
                total.append([t,name,k,r["n"],r["left"],y["None"]["lead"],y["All"]["lead"],
                              y["None"]["exact"],y["All"]["exact"],e["gain"],e["loss"],
                              *[f'{e[v]:.1f}'for v in ("points","low","high")]])
        for label,x in study["Four"]["margins"]["panels"].items():
            for panel,v in x.items():
                y = v["exact"]["delta"]
                checks.append([t,label,panel,v["n"],v["left"],
                               *[v[arm][key]for arm in ("lead","exact") for key in ("first","second")],
                               y["gain"],y["loss"],*[f'{y[k]:.1f}'for k in ("points","low","high")]])
        for arm in EDITS:
            if arm=="Identity":
                continue
            conditions.append([t,arm,*[study[panel]["branches"][key][arm]["exact"]
                    for panel in ("All","Common","Four")for key in BRANCHES]])
        for panel in ("Common","Four"):
            p = study[panel]
            for arm in ("All","M20","First","Later","Selected","Rest","Wide"):
                comparisons.append([t,panel,arm,*[str(d[a])if a in ("gain","loss")else f"{d[a]:.1f}"
                     for d in p["edits"][arm].values()for a in ("gain","loss","points","low","high")]])
            for key,z in p["excess"].items():
                excursions.append([t,panel,key,*[f'{s[v]:.2f}' for s in z.values()for v in ("count","norm")]])
    table("main",total)
    table("arms",conditions)
    table("joint",comparisons)
    table("outside",excursions)
    table("margins",checks)


if __name__=="__main__":
    result = {tag:evaluate(tag)for tag in TAGS if "--partial"not in sys.argv or
              (DATA/("ranges_"+tag+".json.gz")).is_file()}
    assert result
    render(result)
    (HERE/"ranges.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

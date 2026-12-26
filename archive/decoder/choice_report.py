"""Recheck the calibration objective and score the fixed connection sets."""
import json
import sys

import numpy as np

from chain import BACKGROUND, PROMPTS, FOUR, FROZEN
from chain_report import INPUTS,table,score,parse,same,GOALS,count
from choose import plans,solve,sets
from settings import DATA,HERE,snapshot,development
from upper_cpu import DIGEST,REV


def costs(raw):
    assert raw["rows"]==development() and raw["prompt"]==PROMPTS["original"]
    assert raw["meta"]["revision"]==REV and raw["meta"]["sha256"]==DIGEST
    total=np.zeros((14,8))
    for key in BACKGROUND:
        n=0
        for part in raw["backgrounds"][key]["parts"]:
            errors=np.asarray(part["errors"])
            assert errors.shape==(4,14,8) and (errors>=0).all()
            assert (errors[:,:,-1]==0).all()
            assert max(part["checks"])<2e-5 and len(part["checks"])==4
            ids=np.asarray(part["ids"])
            assert ids.shape==(min(len(raw["rows"])-n,raw["batch"]),4)
            assert ((ids>=0)&(ids<151936)).all()
            n+=len(ids)
            total+=errors.sum(0)
        assert n==261
    path,levels=solve(total)
    assert json.loads(json.dumps(path))==raw["optimum"] and levels==raw["chosen"]
    # Traverse heads in reverse order using polynomials over min and plus.
    best=np.array([0.])
    for row in total[::-1]:
        step=np.full(len(best)+3,np.inf)
        for j,x in enumerate(row):
            dest=step[j.bit_count():j.bit_count()+len(best)]
            np.minimum(dest,best+x,out=dest)
        best=step
    assert np.allclose([cost for cost,_ in path],best,rtol=1e-13,atol=1e-13)
    return path,levels


def loc(edges,role):
    return ",".join(str(i) for i,t in edges if t==role) or "--"


def name(key):
    codes={"p90":"90","p95":"95","p99":"99","p999":"99.9","best4":"Best four",
           "best6":"Best six","all_six":"All, six","other":"Complement","no22":"Omit 22",
           "none_later":"None later","cut":"Cut","no20":"Omit M20","only20":"M20 only",
           "six_lower":"Six lower","old_left":"Old left","old_right":"Old right","rest":"Other later"}
    if key.startswith("omit_"):
        return "Omit "+key[5:]
    if key.endswith("_live"):
        return codes[key[:-5]]+", live"
    return codes[key]


def analysis(calibration=False,partial=False):
    raw=snapshot("choose")
    path,levels=costs(raw)
    selected=sets(path,levels)
    assert all(set(v)==set(selected[k]) for k,v in FROZEN.items())
    assert set(FOUR)==set(selected["best4"])
    design=list(plans(path,levels))
    visible=[]
    for k in selected:
        v=selected[k]
        visible.append([name(k),len(v),f"{100*(1-path[len(v)][0]/path[0][0]):.3f}",
                        *[loc(v,p) for p in "TUR"]])
    old=sum(sum(np.array(part["errors"])[:,h,sum(1<<i for i,p in enumerate("TUR") if (h,p) in FOUR)].sum()
                for h in range(14)) for data in raw["backgrounds"].values() for part in data["parts"])
    visible.append(["Old",len(FOUR),f"{100*(1-old/path[0][0]):.3f}",*[loc(FOUR,p)for p in "TUR"]])
    table("choice_edges",visible)
    print(visible)
    if calibration:return
    summary={}
    keys=[n for n,_,_ in design]
    results={k:[name(k)] for k in keys}
    active=[tag for tag in PROMPTS if (DATA/("choice_"+tag+".json.gz")).is_file()]
    assert active and (set(active)==set(PROMPTS) or partial)
    for tag in active:
        data=snapshot("choice_"+tag)
        ref=snapshot("chain_"+tag)
        native=parse(ref["native"])
        assert data["rows"]==ref["rows"]==INPUTS
        assert ref["demonstrations"]==data["prompt"]==PROMPTS[tag]
        assert data["meta"]["revision"]==REV and data["meta"]["sha256"]==DIGEST
        assert json.loads(json.dumps(design))==data["jobs"]
        assert data["batch"]==ref["meta"]["batch"]
        assert set(data["results"])==set(BACKGROUND)
        output=summary[tag]={}
        for k in keys:
            runs={}
            for b,obs in data["results"].items():
                assert set(obs)==set(keys)
                now=parse(obs[k])
                baseline=parse(ref["conditions"][b]["all"])
                hits=same(now,GOALS)
                r=score(now,native)
                r["same_all"]=count(same(now,baseline))
                r["kept_all"]=count(hits&same(baseline,GOALS))
                output.setdefault(k,{})[b]=r
                runs[b]=hits
            for metric in ("exact","kept_all"):
                results[k].extend(output[k][b][metric]for b in BACKGROUND)
            output[k]["both"]=count(np.logical_and.reduce(list(runs.values())))
            results[k].append(output[k]["both"])
    table("choice_answers",list(results.values()))
    (HERE/"choice_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    analysis("--calibration" in sys.argv,"--partial" in sys.argv)

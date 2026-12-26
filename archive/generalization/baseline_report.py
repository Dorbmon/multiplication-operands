"""Distinguish recipient-specific answers from an increment tied to the subtracted fact."""
import json
import sys
from collections import Counter
import numpy as np

from baseline_plan import (CORNERS, DATA, FACTS, LEVELS, MODELS, ORDER, PREFIX, READ, ROOT,
                           cases, design, focus, high, load, target, total, variants)


def decode(rows,meta):
    lut = dict(zip(meta["digits"],range(10),strict=True))
    def number(a):
        v = 0
        for j,i in enumerate(a):
            if j and i==meta["nl"][0]:
                return v if j==1 or a[0]!=meta["digits"][0] else -1
            if i not in lut:
                return -1
            v = 10*v+lut[i]
        return -1
    assert rows.shape[-1]==4
    return np.array([number(z) for z in rows.reshape(-1,4)]).reshape(rows.shape[:-1])


def verify(key):
    d = load(key)
    m = d["meta"]
    plan = design()
    assert d["key"]==key and d["variants"]==variants(key)
    assert d["names"]==["base","zero",*variants(key)]
    assert d["facts"]==list(map(list,FACTS)) and d["panel"]==json.loads(json.dumps(plan))
    assert (m["name"],m["revision"])==MODELS[key] and m["prefix"]==PREFIX
    assert len(m["layers"])==LEVELS[key] and len(bytes.fromhex(d["source_sha"]))==32
    assert not m["bos"] and len(m["digits"])==10 and len(m["nl"])==1
    lookup = np.array(m["digits"]+m["nl"])
    old = decode(np.array(d["clean"]),m)
    bank = dict(zip(FACTS,old,strict=True))
    ok = {q:v==total(q) for q,v in bank.items()}
    results = {}
    for batch in ["questions","isolated"]:
        ids = np.array(d[batch]["ids"])
        z = np.array(d[batch]["logits"])
        assert ids.shape==(len(d["names"]),len(plan[batch]),4)
        assert z.shape==ids.shape+(11,) and np.isfinite(z).all()
        assert np.array_equal(ids[0],ids[1]) and np.array_equal(z[0],z[1])
        valid = np.isin(ids,lookup)
        assert np.array_equal(ids[valid],lookup[z.argmax(-1)][valid])
        results[batch] = dict(zip(d["names"],decode(ids,m),strict=True))
        seen = {}
        for j,(n,b,c,f,g,h) in enumerate(plan[batch]):
            a = ids[0,j].tolist()
            assert seen.setdefault((n,b),a)==a
            if (c,f)==(g,h):
                assert np.all(ids[:,j]==ids[0,j])
            if batch=="isolated":
                assert (n,b)==(g,h)
    return plan,results,ok


def count(q):
    return int(np.asarray(q,dtype=bool).sum())


def estimate(mask,group,first,second):
    # Each cell in one arithmetic set shares a total. Keep them together.
    g,idx = np.unique(group[mask],return_inverse=True)
    delta = (first[mask].astype(int)-second[mask].astype(int)).sum(1)
    n = np.bincount(idx)*first.shape[1]
    w = np.random.default_rng(1209).multinomial(len(g),np.full(len(g),1/len(g)),10000)
    reps = (w@np.bincount(idx,weights=delta))/(w@n)
    return [100*float(q) for q in [delta.sum()/n.sum(),*np.quantile(reps,[.025,.975])]]


def study(key):
    plan,r,ordinary = verify(key)
    rows = cases()
    short = focus()
    y = np.array([total(a) for a,b,c,d in rows])
    target_pair = np.array([[target(i,total(c)) for i in (a,b)] for a,b,c,d in rows])
    multiplied = np.array([[[i[0]*q[1] for q in (c,d)] for i in (a,b)] for a,b,c,d in rows])
    requested = np.array([total(c) for a,b,c,d in rows])
    calfacts = r["isolated"]["base"][plan["calibration"]].reshape(-1,2,2)
    original = r["questions"]["base"][plan["cells"]].reshape(-1,2,2,2)
    source = np.array([all(ordinary[t] for t in (high(a),high(b),c,d)) for a,b,c,d in rows])
    good = (original==y[:,None,None,None]).all((1,2,3)) & source
    hp = np.array([[total(high(a)),total(high(b))] for a,b,c,d in rows])
    good &= (calfacts==hp[:,:,None]).all((1,2))
    assert np.all(10*(requested[:,None]-hp)+y[:,None]==target_pair)
    assert all(len(set([(a//10)%10,*((t//10)%10)]))==3 for a,t in zip(y,target_pair,strict=True))
    assert np.all(multiplied[:,:,0]!=multiplied[:,:,1])
    assert np.all(multiplied!=y[:,None,None]) and not (multiplied[:,:,:,None]==target_pair[:,None,None,:]).any()
    mask = {"all":np.ones(len(rows),bool),"clean":good}
    results = dict(total=len(rows),recipients=len(set(x[:2] for x in rows)),totals=len(set(y)),
                   clean=count(good),clean_totals=len(set(y[good])),cells={},special={})
    for arm in variants(key):
        z = r["questions"][arm]
        v = z[plan["cells"]].reshape(-1,2,2,2)
        diag = v[:,(0,1),(0,1)]
        off = v[:,(0,1),(1,0)]
        match = (diag==target_pair[:,:,None]).all(-1)
        row = (off==target_pair[:,:,None]).all(-1)
        col = (off==target_pair[:,::-1,None]).all(-1)
        assert not (row&col).any()
        def calibration(k):
            return r["isolated"][arm][plan[k]]
        cal = (calibration("calibration").reshape(-1,2,2)==requested[:,None,None]).all(-1)
        reverse = z[plan["reversal"]]
        not_identity = np.array([[n//10!=b for n,b in t[:2]] for t in rows])
        part = results["cells"][arm] = {}
        for label,active in mask.items():
            def num(t):
                return count(t[active])
            hits = dict(n=num(active),cal=num(cal),paired=num(match),cal_paired=num(cal&match),
                single=num(diag==target_pair[:,:,None]),multiplier=num((diag==multiplied).all(-1)),
                unchanged=num((diag==y[:,None,None]).all(-1)),rev_n=num(not_identity),
                rev_ok=num(not_identity&(reverse==y[:,None])),row=num(row),col=num(col),
                row_hit=num(match&row),col_hit=num(match&col),off_m=num((off==multiplied).all(-1)),
                off_kept=num((off==y[:,None,None]).all(-1)),both=num(match.all(-1)),
                eight_row=num((match&row).all(-1)),eight_col=num((match&col).all(-1)),
                n_total=len(set(y[active])),n_pair=len(set(y[active&match.any(-1)])),
                interval=estimate(active,y,row,col))
            part[label] = hits
        # Separate neighbourhood of the two 9B cases.
        obs = z[plan["special"]]
        base = r["questions"]["base"][plan["special"]]
        native = r["isolated"]["base"][plan["special_cal"]]
        allowed = [ordinary[high(t)] and all(ordinary[d] for d in ORDER) for t in short]
        usable = (base==np.array(list(map(total,short)))[:,None]).all(1)&allowed
        usable &= (native==np.array([total(high(t)) for t in short])[:,None]).all(1)
        correct = obs==np.array([target(t,24) for t in short])[:,None]
        first = correct[:,0]&correct[:,1]
        second = correct[:,0]&correct[:,2]
        special = results["special"][arm] = {}
        for label,m in [("all",np.ones(len(short),bool)),("clean",usable)]:
            def hits(t):
                return count(m&t)
            special[label] = dict(n=count(m),single=correct[m].sum(0).tolist(),
                first=hits(first),second=hits(second),either=hits(first|second),three=hits(first&second),
                four=hits(correct.all(1)),all_cal=hits((calibration("special_cal")==24).all(1)))
        special["motivating"] = {str(n):obs[short.index((n,4))].tolist() for n in (88,93)}
        special["all_four"] = [t[0] for t,h in zip(short,correct,strict=True) if h.all()]
    for j in (READ[key],READ[key]+1,READ[key]+2):
        print(key,j,results["cells"]["both"+str(j)]["all"])
        print("24",results["special"]["both"+str(j)])
    return results


def render(data):
    main,cross,specific = [],[],[]
    def cells(d,keys):
        return [d[k] for k in keys.split()]
    for key,a in data.items():
        name = {"q25":"2.5","q35b":"9B"}[key]
        scan = []
        for arm,(site,where) in variants(key).items():
            if site in range(READ[key],READ[key]+3):
                for tag in ("all","clean"):
                    ticks = [name,tag.title(),site,where]
                    t = a["cells"][arm][tag]
                    main.append([*ticks,t["n"]*2,*cells(t,"cal single paired cal_paired multiplier unchanged rev_n rev_ok n_pair n_total")])
                    cross.append([*ticks,t["n"]*2,*cells(t,"row col row_hit col_hit both eight_row eight_col off_m off_kept"),
                                  *[f"{v:.1f}" for v in t["interval"]]])
                    u = a["special"][arm][tag]
                    specific.append([*ticks,u["n"],*u["single"],*cells(u,"first second either three four all_cal")])
            if where=="RE":
                v = a["cells"][arm]
                scan.append([site,*[k for t in ("all","clean") for k in cells(v[t],"cal multiplier paired row col both eight_row eight_col")]])
        if key=="q25":write("scan",scan)
    write("main",main)
    write("cross",cross)
    write("specific",specific)


def write(label,t):
    p = ROOT.parent/"tables"/("baseline_"+label+".tex")
    p.write_text("".join(" & ".join(map(str,z))+r" \\"+"\n" for z in t))


def main(partial=False):
    data = {k:study(k) for k in READ if not partial or (DATA/("baseline_"+k+".json.gz")).exists()}
    assert data
    render(data)
    (ROOT/"baseline.json").write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

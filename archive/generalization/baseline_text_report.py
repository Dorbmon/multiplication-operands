"""Measure how much changing the visible first token alone can reproduce."""
import gzip
import json
import sys
import numpy as np

from baseline_plan import DATA, READ, ROOT, cases, high, load, target, total, variants
from baseline_report import count, decode, verify


def measure(key):
    plan,r,ok = verify(key)
    obs = load(key)
    t = json.loads(gzip.decompress((DATA/("baseline_text_"+key+".json.gz")).read_bytes()))
    assert t["meta"]==obs["meta"] and t["key"]==key
    m = t["meta"]
    rows = sorted({v[:2] for v in plan["questions"]})
    assert t["rows"]==list(map(list,rows)) and len(rows)==144
    assert t["batch"]==obs["bs"]*(len(variants(key))+2)
    x,z = np.array(t["ids"]),np.array(t["scores"])
    assert x.shape==(11,len(rows),4) and z.shape==x.shape+(11,) and np.isfinite(z).all()
    tok = np.array(m["digits"]+m["nl"])
    assert np.all(x[1:,:,0]==tok[:-1,None])
    assert np.all(z[:,:,0]==z[:1,:,0])
    free = np.isin(x,tok)
    free[1:,:,0] = False
    assert np.array_equal(x[free],tok[z.argmax(-1)][free])
    raw = dict(zip(obs["names"],np.array(obs["questions"]["ids"]),strict=True))
    inds = np.array([rows.index(v[:2]) for v in plan["questions"]])
    assert np.array_equal(x[0,inds],raw["base"])
    valid = np.isin(x[0,:,0],tok[:-1])
    j = np.flatnonzero(valid)
    assert np.array_equal(x[0,j],x[np.argmax(x[0,j,0,None]==tok[:-1],axis=1)+1,j])
    check = None
    if key=="q25":
        # The final-layer intervention at E can affect future steps only
        # through the token. Compare every trajectory beginning with a digit.
        last = raw["both24"]
        sel = np.isin(last[:,0],tok[:-1])
        source = 1+np.argmax(last[sel,:1]==tok[:-1],axis=1)
        assert np.array_equal(x[source,inds[sel]],last[sel])
        check = count(sel)
    pairs = cases()
    y = np.array([total(a) for a,b,c,d in pairs])
    goal = np.array([[target(i,total(c)) for i in (a,b)] for a,b,c,d in pairs])
    assert np.all((goal//10%10)!=(y[:,None]//10%10))
    which = np.array(plan["cells"]).reshape(-1,2,2,2)[:,(0,1),(0,1)]
    clean = np.array([all(ok[t] for t in (high(a),high(b),c,d)) for a,b,c,d in pairs])
    local = r["isolated"]["base"][plan["calibration"]].reshape(-1,2,2)
    hp = np.array([[total(high(a)),total(high(b))] for a,b,c,d in pairs])
    clean &= (local==hp[:,:,None]).all((1,2))
    clean &= (r["questions"]["base"][which]==y[:,None,None]).all((1,2))
    fits = decode(x[1:],m)
    recipient = inds[which[:,:,0]]
    text_ok = fits[goal//100,recipient]==goal
    held = y[:,None]//100==goal//100
    masks = dict(all=np.ones_like(goal,bool),clean=np.broadcast_to(clean[:,None],goal.shape))
    masks.update(same=masks["clean"]&held,different=masks["clean"]&~held)
    result = {"terminal":check,"conditions":{}}
    for arm,(i,sites) in variants(key).items():
        if i not in range(READ[key],READ[key]+3):continue
        exact = (r["questions"][arm][which]==goal[:,:,None]).all(-1)
        leads = (raw[arm][which][:,:,:,0]==tok[goal//100,None]).all(-1)
        text = leads&text_ok
        assert not (exact&~leads).any()
        stats = result["conditions"][arm] = {}
        for label,mask in masks.items():
            stats[label] = dict(n=count(mask),first=count(mask&leads),text=count(mask&text),full=count(mask&exact),
                                only_full=count(mask&exact&~text),only_text=count(mask&text&~exact),
                                shared=count(mask&text&exact),forced=count(mask&text_ok))
    print(key,"terminal",check,result["conditions"]["both"+str(READ[key]+1)])
    return result


def main(partial=False):
    results = {k:measure(k) for k in READ if not partial or (DATA/("baseline_text_"+k+".json.gz")).exists()}
    assert results
    data = []
    for k,result in results.items():
        for arm,tests in result["conditions"].items():
            i,sites = variants(k)[arm]
            for label,t in tests.items():
                if sites!="RE" or i!=READ[k]+1:
                    if label in ("same","different"):continue
                data.append(["2.5" if k=="q25" else "9B",i,sites,label.title(),*t.values()])
    dest = ROOT.parent/"tables"/"baseline_text.tex"
    dest.write_text("".join(" & ".join(map(str,r))+r" \\"+"\n" for r in data))
    (ROOT/"baseline_text.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main("--partial" in sys.argv)

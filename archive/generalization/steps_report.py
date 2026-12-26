"""Score paired natural and synthetic values on every permitted digit triple."""
import gzip
import json
import sys
import numpy as np

from steps_plan import (CODES, DATA, DIGITS, LEFT, MODELS, NAMES, ROOT, TRIPLES, category, roster,
                        sources, transformed)
from notation_report import bfloat, MODEL
from checkpoints import MODELS as ID

X,Y,Z,D = np.array(TRIPLES).T
CLASS = np.array([category(*row) for row in TRIPLES])
L = np.array(LEFT)[:,None]
TARGET = L*D[None,:]
INDEX = {d:np.flatnonzero(D==d) for d in DIGITS}
LABELS = ["Neither","Parity","Five","Both"]
SIZE = len(LEFT)*len(DIGITS)
GROUPS = {i:[np.flatnonzero((CLASS==i)&(D==d)) for d in DIGITS] for i in range(4)}
assert np.array_equal(np.bincount(CLASS),[8,40,16,8])
assert all(len(ix) for cat in GROUPS.values() for ix in cat)


def validate(key):
    obs = json.loads(gzip.decompress((DATA/f"steps_{key}.json.gz").read_bytes()))
    meta,banks = sources(key)
    assert obs["meta"]==meta and (meta["name"],meta["revision"])==ID[key]
    assert MODELS[key]==(obs["layer"],obs["heads"]) and obs["key"]==key
    assert obs["group"]==(1 if key=="q25" else 0)
    assert obs["rows"]==roster() and obs["triples"]==list(map(list,TRIPLES))
    assert obs["names"]==NAMES
    formulas = transformed(banks)
    assert np.array_equal(bfloat(np.stack([formulas[k] for k in CODES])),obs["codes"])
    # Independent reconstruction using integer coefficients.
    for source,bank in banks.items():
        for j,(x,y,z,d) in enumerate(TRIPLES):
            assert 5 not in (x,y,z,d) and len({x,y,z,d})==4 and x+y==z+d
            co = np.zeros(9,int)
            co[x-1] += 1
            co[y-1] += 1
            co[z-1] -= 1
            assert co.sum()==1 and co@np.arange(1,10)==d and co[d-1]==0
            v = co@bank
            assert np.allclose(v,formulas[source+"_sum"][j],rtol=0,atol=1.e-10)
            a = formulas[source+"_scale"][j]-bank[4]
            b = bank[co!=0]-bank[4]
            assert np.isclose(a@a,(b*b).sum()/3,rtol=1.e-10)
    ids,logits = [np.concatenate([p[k] for p in obs["parts"]],axis=1) for k in ("ids","scores")]
    assert ids.shape==(len(NAMES),len(roster()),4) and logits.shape==ids.shape+(11,)
    assert np.isfinite(logits).all() and meta["nl"]==[198] and meta["digits"]==list(range(15,25))
    tokens = np.array(meta["digits"]+meta["nl"])
    recorded = np.isin(ids,tokens)
    assert np.array_equal(ids[recorded],tokens[logits.argmax(-1)][recorded])
    for p in [ids,logits]:
        rows = dict(zip(NAMES,p.reshape(len(NAMES),len(LEFT),len(TRIPLES),*p.shape[2:]),strict=True))
        assert np.array_equal(rows["base"],rows["sham"])
        assert np.array_equal(rows["initial"][:,:,0],rows["ordinary_sum"][:,:,0])
        assert np.array_equal(rows["later"][:,:,0],rows["ordinary_true"][:,:,0])
        for k in ("base","target","ordinary_true","item_true"):
            for ix in INDEX.values():
                assert (rows[k][:,ix]==rows[k][:,ix[:1]]).all(),(k,ix)
        assert (rows["base"]==rows["base"][:,:1]).all()
    return dict(zip(NAMES,ids.reshape(len(NAMES),len(LEFT),len(TRIPLES),4),strict=True)),banks,formulas


def average(v,c):
    # v is left x triple. Each digit's mean counts once per residue condition.
    return np.stack([v[:,q].mean(axis=1) for q in GROUPS[c]],1)


def parse(seq):
    y = np.full(seq.shape[:-1],-1,dtype=int)
    for t in (2,3):
        ok = ((seq[...,:t]>=15)&(seq[...,:t]<=24)).all(-1)&(seq[...,0]!=15)&(seq[...,t]==198)
        y[ok] = (seq[...,:t][ok]-15)@(10**np.arange(t-1,-1,-1))
    return y


def observations(ids):
    outputs = {k:parse(v) for k,v in ids.items()}
    first = np.where(TARGET>=100,TARGET//100,TARGET//10)
    eligible = (outputs["base"]==5*L)&(outputs["target"]==TARGET)
    keep = average(eligible,3)==1
    for c in range(3):
        assert np.array_equal(keep,average(eligible,c))
    masks = dict(all=np.ones_like(keep),clean=keep,unit=np.broadcast_to(np.gcd(L,10)==1,keep.shape),
                 changed=average(first!=np.where(5*L>=100,5*L//100,5*L//10),3)==1)
    cells = {}
    for label,y in outputs.items():
        length = (y>=10)&((TARGET>=100)==(y>=100))
        metrics = dict(exact=y==TARGET,first=ids[label][:,:,0]==first+15,length=length,
                       parity=length&((y-TARGET)%2==0),five=length&((y-TARGET)%5==0),
                       last=length&((y-TARGET)%10==0),base=y==5*L,
                       positive=(y==X*L)|(y==Y*L),negative=y==Z*L,
                       true=y==outputs[("item" if label.startswith("item") else "ordinary")+"_true"])
        assert np.all(~metrics["exact"]|metrics["last"])
        assert np.all((metrics["parity"]&metrics["five"])==metrics["last"])
        cells[label] = [{metric:average(v,c) for metric,v in metrics.items()} for c in range(4)]
    return cells,masks


def contributors(ids):
    """On the eight Both triples reverse d and z while holding both positive inputs fixed."""
    a=np.flatnonzero((CLASS==3)&(Z<D))
    b=np.array([TRIPLES.index((x,y,d,z)) for x,y,z,d in [TRIPLES[j] for j in a]])
    assert len(a)==4 and np.all(CLASS[b]==3)
    assert np.array_equal(np.sort(np.r_[a,b]),np.flatnonzero(CLASS==3))
    keep=(np.gcd(L,10)==1)&(CLASS==3)
    out={}
    def two(v):
        return int((v[:,a]&v[:,b]).sum())
    for label in CODES:
        y=parse(ids[label])
        valid=keep&(y>=10)&((y>=100)==(TARGET>=100))
        which=[valid&((y-t*L)%10==0) for t in (D,X,Y,Z)]
        assert np.all(np.sum(which,axis=0)<=1)
        if label.endswith('_omit'):
            assert np.array_equal(ids[label][:,a],ids[label][:,b])
            assert not two(which[0])
        if label.endswith('_sum'):
            nw=label.split('_')[0]+'_omit'
            mean=parse(ids[nw])
            inc=keep&(mean>=10)&((mean>=100)==(TARGET>=100))&((mean-TARGET)%10==0)
        m,x,h,z=which
        both=valid[:,a]&valid[:,b]
        same=both&((y[:,a]-y[:,b])%10==0)
        v=out[label]=dict(n=int(keep.sum()),valid=int(valid.sum()),target=int(m.sum()),
            positive=int((x|h).sum()),negative=int(z.sum()),other=int((valid&~(m|x|h|z)).sum()),
            pairs=two(keep),paired_valid=two(valid),unchanged=int(same.sum()),paired=two(m),
            both_subtracted=two(z),by_digit=[int(m[:,j].sum()) for j in np.flatnonzero(CLASS==3)])
        if label.endswith('_sum'):
            v.update(gained=int((m&~inc).sum()),lost=int((inc&~m).sum()))
        assert v['valid']==sum(v[k] for k in ('target','positive','negative','other'))
        assert v['paired']+v['unchanged']<=v['paired_valid']
    return out


def summarize(key):
    ids,banks,formulas = validate(key)
    cells,masks = observations(ids)
    out = {"n":{k:int(m.sum()) for k,m in masks.items()},"geometry":{},"tests":{},"changes":{}}
    for name,bank in banks.items():
        target = formulas[name+"_true"]
        baseline = np.square(target-bank[4]).sum(-1)
        for arm in ["sum","scale","omit"]:
            k = name+"_"+arm
            diff = np.square(formulas[k]-target).sum(-1)
            assert np.all(baseline>0)
            out["geometry"][k] = [float(average((diff/baseline)[None,:],c).mean()) for c in range(4)]
    for label,categories in cells.items():
        out["tests"][label] = [{name:{metric:float(values[mask].mean()) for metric,values in cell.items()}
                                for name,mask in masks.items()} for cell in categories]
    out["contributors"]=contributors(ids)
    # Repeat complete left numbers with their multiplicities. No resampling of
    # the eight requested digits or treating multiple analogies as extra cases.
    rng = np.random.default_rng(65110)
    w = rng.multinomial(len(LEFT),np.full(len(LEFT),1/len(LEFT)),size=10000)
    for arm in ["ordinary_sum","ordinary_scale","item_sum","item_scale"]:
        vec = [a["exact"] for a in cells[arm]]
        out["tests"][arm][3]["digits"] = [[float(v.mean()) for v in values.T] for values in vec]
        for j in [0,1,2]:
            for panel in ["all","clean"]:
                mask = masks[panel]
                a = (vec[3]-vec[j])*mask
                vals = (w@a.sum(1))/(w@mask.sum(1))
                out["changes"][f"{arm}_{j}_{panel}"] = dict(diff=float(a.sum()/mask.sum()),
                                  low=float(np.quantile(vals,.025)),high=float(np.quantile(vals,.975)))
    return out


def render(s):
    rows,controls,bydigit,gaps,reverse = [],[],[],[],[]
    def pct(x):
        return f"{x*100:.1f}"
    for key,t in s.items():
        label = MODEL[key]
        for arm,tag in [("ordinary_sum","Equation"),("ordinary_scale","Eq. scaled"),
                        ("item_sum","Item"),("item_scale","Item scaled")]:
            for c,v in enumerate(t["tests"][arm]):
                rows.append([label,tag,LABELS[c],f'{t["geometry"][arm][c]:.2f}',
                             *[pct(v["all"][k]) for k in ["first","exact","base","positive","negative"]],
                             pct(v["changed"]["first"]),pct(v["clean"]["exact"]),
                             *[pct(v["unit"][k]) for k in ["length","parity","five","last"]]])
            for c,values in enumerate(t["tests"][arm][3]["digits"]):
                # Show the triple average in percent even for the unequal numbers
                # of parity-only triples. Keep full precision through aggregation.
                bydigit.append([label,tag,LABELS[c],*[pct(t0) for t0 in values]])
            for j in (0,1,2):
                diffs = [t["changes"][f"{arm}_{j}_{p}"] for p in ("all","clean")]
                gaps.append([label,tag,LABELS[j],*[pct(diff[k]) for diff in diffs for k in ("diff","low","high")]])
        for run,tag in [("ordinary_true","Entry"),("ordinary_sum","Sum"),("ordinary_scale","Scaled"),
                          ("ordinary_omit","Mean"),("item_true","Item entry"),("item_sum","Item sum"),
                          ("item_scale","Item scaled"),("item_omit","Item mean")]:
            v=t["contributors"][run]
            reverse.append([label,tag,
                            *[v[k] for k in ("n","valid","target","positive","negative","other",
                                             "pairs","paired_valid","unchanged","paired","both_subtracted")]])
        for k,tag in [("base","Ordinary"),("ordinary_true","Entry"),("ordinary_sum","Sum"),
                      ("ordinary_omit","Mean of two"),("first","First head"),("second","Second head"),
                      ("initial","Sum first"),("later","Sum later"),("item_true","Item entry"),
                      ("item_sum","Item sum"),("item_omit","Item mean")]:
            v = t["tests"][k][3]
            controls.append([label,tag,*[t["n"][p] for p in ["all","clean","unit"]],
                             *[int(round(t["n"][p]*v[p][m])) for p in ["all","clean"]
                               for m in ["first","last","exact"]]])
    for task,items in [("scores",rows),("digits",bydigit),("gaps",gaps),("controls",controls),("reverse",reverse)]:
        assert all(row[0] in MODEL.values() for row in items)
        (ROOT.parent/"tables"/("steps_"+task+".tex")).write_text("".join(
            " & ".join(map(str,row))+r" \\"+"\n" for row in items))


if __name__=="__main__":
    s = {}
    for key in MODELS:
        if "--partial" in sys.argv and not (DATA/f"steps_{key}.json.gz").exists():continue
        t = s[key] = summarize(key)
        print(key,t["n"])
        for k in ["ordinary_true","ordinary_sum","ordinary_scale","item_true","item_sum",
                  "item_scale","first","second","initial","later"]:
            print(k,"exact",*[round(v["all"]["exact"]*100,1) for v in t["tests"][k]],
                  "first",*[round(v["all"]["first"]*100,1) for v in t["tests"][k]])
    if s:
        render(s)
        (ROOT/"steps.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")

"""Which timing and which operator sources switch both new arithmetic answers?"""
import json
import numpy as np
from operation_plan import (GROUP, HEAD, LEVEL, MASKS, NAMES, PREFIX, ROOT, SCANS, SOLO, arms,
                            load, prompts, sample, subset, targets)
from arrival_report import tokens
from checkpoints import MODELS


def validate():
    d = load()
    names,heads = arms()
    m = d["meta"]
    assert (m["name"],m["revision"])==MODELS["q25"] and m["prefix"]==PREFIX
    assert m["heads"]==len(HEAD) and not m["bos"] and len(m["layers"])==24
    assert m["digits"]==list(range(15,25)) and m["nl"]==[198]
    assert d["names"]==names and d["heads"]==heads and d["level"]==LEVEL
    assert d["rows"]==[list(q) for q in sample()]
    assert d["tokens"]==[[[tokens(PREFIX+w) for w in t] for t in prompts(r)] for r in sample()]
    assert d["prefixes"]==[tokens(PREFIX+"("+str(i)+op) for i in range(2,10) for op in "*+"]
    assert np.array(d["code"]).shape==(16,896)
    for (e,f,u,v,g),slots in zip(sample(),d["slots"],strict=True):
        expected = [(e,"*",u,"+"),(u,"*",e,"+"),(e,"+",u,"*"),(u,"+",e,"*")]
        for (i,j),(x,h,y,k) in zip(slots,expected,strict=True):
            assert d["prefixes"][i]==tokens(PREFIX+"("+str(x)+h)
            assert d["prefixes"][j]==tokens(PREFIX+"("+str(y)+k)
    ids,z = np.array(d["ids"]),np.array(d["scores"])
    assert ids.shape==(len(names),len(sample()),2,3) and z.shape==ids.shape+(11,) and np.isfinite(z).all()
    lookup = np.array(m["digits"]+m["nl"])
    valid = np.isin(ids,lookup)
    assert np.array_equal(ids[valid],lookup[z.argmax(-1)][valid])
    for q in [ids,z]:
        t = dict(zip(names,q,strict=True))
        for a,b in [("base","sham"),("base","mask0"),("base","cut24"),("whole_late","cut14"),
                    ("kv","mask2"),("to_RED","mask2")]:
            assert np.array_equal(t[a],t[b])
        assert np.array_equal(t["cut0"],t["base"][:,::-1])
        for a,b in [("to_D","base"),("to_R","to_RD"),("to_E","to_ED"),("to_RE","mask2")]:
            assert np.array_equal(t[a][:,:,0],t[b][:,:,0])
    return dict(zip(names,ids,strict=True))


def stats(ids):
    goals = np.array([targets(t) for t in sample()])
    def full(y):
        assert y.min()>=10 and y.max()<100
        return np.stack([y//10+15,y%10+15,np.full_like(y,198)],-1)
    base = full(goals[:,[0,0]])
    op = full(goals[:,1:])
    args = op[:,::-1]
    def both(x,y):
        return (x==y).all((1,2))
    correct = both(ids["base"],base)&both(ids["literal"],op)
    triple = np.all(np.diff(np.sort(goals//10,axis=1),axis=1)!=0,axis=1)
    novel = np.array(subset())
    first = {k:both(x,op) for k,x in ids.items()}
    second = {k:both(x,args) for k,x in ids.items()}
    old = {k:both(x,base) for k,x in ids.items()}
    def score(v):
        return int(v.sum())
    out = {}
    for panel,mask in {"all":np.ones(len(goals),bool),"clean":correct,"different":triple,
                       "new":novel,"newclean":novel&correct}.items():
        def count(v):
            return score(v&mask)
        groups,ix = np.unique(np.array(sample())[mask,:4],axis=0,return_inverse=True)
        t = out[panel] = dict(n=score(mask),groups=len(groups),clean=count(correct),counts={},diff={})
        for label,y in ids.items():
            v = (y==op).all(-1)
            t["counts"][label] = dict(operation=count(first[label]),arguments=count(second[label]),
                         retained=count(old[label]),to_sum=count(v[:,0]),to_product=count(v[:,1]),
                         first_op=count((y[:,:,0]==op[:,:,0]).all(1)),same=count(both(y,ids["base"])))
        late = second["cut15"]
        t["joint"] = {}
        success = {}
        for name,change,added in [("op","mask2","op_late"),("whole","mask15","whole_late")]:
            result = first[change]&late&old[added]
            success[name] = result
            t["joint"][name] = dict(early=count(first[change]),late=count(late),added=count(old[added]),
                both=count(first[change]&late),all=count(result),distinct=len(np.unique(ix[result[mask]])))
        # Secondary summaries of the two narrow peaks and their overlap.
        # Retain the inputs of six-answer successes so they can be checked.
        late_pair = late&second["cut16"]
        t["timing"] = dict(common=count(late_pair),
            changed_lower_lead={label:count(second[label]&(goals[:,1]//10!=goals[:,0]//10))
                                for label in ("cut15","cut16")},
            hits=[list(row) for row,ok in zip(sample(),mask&success["whole"],strict=True) if ok])
        assert len(t["timing"]["hits"])==t["joint"]["whole"]["all"]
        t["joint"]["same_on_op"] = count(both(ids["mask2"],ids["operator"]))
        t["joint"]["same_on_both"] = count(both(ids["mask2"],ids["both"]))
        t["joint"]["same_on_own"] = count(both(ids["base"],ids["own"]))
        if len(groups):
            w = np.random.default_rng(14156).multinomial(len(groups),np.full(len(groups),1/len(groups)),10000)
            den = w@np.bincount(ix)
            for k,p,q in [("late14",late,second["cut14"]),("late16",late,second["cut16"]),
                       ("opposite",first["mask2"],second["mask2"]),("omit",first["mask15"],first["mask13"]),
                       ("only",first["mask2"],first["mask15"]),("kv",first["value"],first["key"]),
                       ("head",first["group"],first["rest"]),("prefix",first["operator"],first["digit"])]:
                delta = (p[mask].astype(int)-q[mask])
                draws = w@np.bincount(ix,weights=delta)/den
                t["diff"][k] = dict(gain=score(delta>0),loss=score(delta<0),
                       points=100*float(delta.mean()),low=100*float(np.quantile(draws,.025)),
                       high=100*float(np.quantile(draws,.975)))
        print(panel,t["n"],len(groups),t["joint"])
    return out


def render(out):
    def write(k,rows):
        p = ROOT.parent/"tables"/("operation_"+k+".tex")
        p.write_text("".join(" & ".join(map(str,r))+r" \\"+"\n" for r in rows))
    def row(k,tag):
        return [tag,*[out[part]["counts"][k][t] for part in ("all","clean","new")
                       for t in ("operation","arguments","retained")]]
    def simple(k,tag):
        return [tag,*[out[part]["counts"][k][t] for part in ("all","clean","new")
                       for t in ("to_sum","to_product","operation","retained")]]
    write("depth",[row(k,i) for i,k in enumerate(SCANS)])
    write("positions",[row(k,"".join(t for j,t in enumerate(NAMES) if (i>>j)&1) or "None")
                       for i,k in enumerate(MASKS)])
    names = {"base":"Original","literal":"Literal","mask15":"All positions","mask2":"Operator",
             "mask13":"Without O","value":"Value","key":"Key","kv":"Key and value",
             "op_late":"O and late","whole_late":"All and late",
             "own":"Isolated own","digit":"New digit","operator":"New operator","both":"New prefix",
             "group":"H5, H7, H13","rest":"Complement"}
    for label in ("R","E","D","RE","RD","ED","RED"):
        names["to_"+label] = "Queries "+label
    write("controls",[simple(k,v) for k,v in names.items()])
    write("heads",[[i,*[out[p]["counts"][k+str(i)][t] for k in ("head","omit") for p in ("all","clean","new")
                           for t in ("operation","retained")]] for i in HEAD])
    pairs,contrasts = [],[]
    title = {"all":"All","clean":"Clean","different":"Different","new":"New","newclean":"New clean"}
    contrast = dict(late14="Late 15 vs. 14",late16="Late 15 vs. 16",opposite="O vs. arguments",
                    omit="All vs. omit O",only="O vs. all",kv="Value vs. key",head="Three vs. rest",prefix="Operator vs. digit")
    for part,t in out.items():
        pairs.append([title[part],t["n"],t["groups"],t["clean"],t["joint"]["op"]["late"],
                      *[t["joint"][k][v] for k in ("op","whole") for v in ("early","added","both","all","distinct")]])
    for k,name in contrast.items():
        entries = []
        for part in ("all","clean","new"):
            v = out[part]["diff"][k]
            entries.extend([v["gain"],v["loss"],*[f"{v[x]:.1f}" for x in ("points","low","high")]])
        contrasts.append([name,*entries])
    write("pairs",pairs)
    write("diff",contrasts)


if __name__=="__main__":
    data = stats(validate())
    render(data)
    (ROOT/"operation.json").write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")

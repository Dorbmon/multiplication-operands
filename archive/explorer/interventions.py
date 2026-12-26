"""Expose complete M20 and read interventions alongside their ordinary answers."""
import json
from pathlib import Path
import numpy as np
from extra import numeral
from roles import packed
from switches import codebook

ROOT=Path(__file__).resolve().parents[1]

def load(key,tag):
    name=f"decoder/data/{key}_{tag}.npz"
    with np.load(ROOT/name) as src:
        fields={k:src[k] for k in src if k.endswith("ids")}
        return name,json.loads(src["meta"].item()),fields

def answers(cols):
    return [[numeral(a) for a in row] for row in zip(*cols,strict=True)]

def holdout(book,tag,title):
    path,m,src=load("factorizations",tag)
    alt,control,c=load("balance",tag)
    assert m["ids"]==control["ids"] and m["questions"]==control["questions"]
    cases=[m["questions"][k] for k in m["ids"]]
    obs=[[n*b] for n,b in cases]
    other=[]
    for n,b in cases:
        a=n//10
        pair,=[[i,j] for i in range(1,10) for j in range(i,10) if i*j==a*b and [i,j]!=sorted([a,b])]
        other.append(pair)
    for site in ("M20","S20"):
        layer=m["active"].index(site)
        index=control["sites"].index(site)
        rules={"ordinary":"Ordinary","add":"Additive fit","product":"Include the high product",
               "other9":"Product from other units","sum":"Include the sum","powers":"Include interactions of powers"}
        comp={"Answer Within Add":"Within-answer correction","Answer Across Add":"Complement of within-answer",
              "First Within Add":"Within-first-digit correction","First Across Add":"Complement of within-first-digit"}
        cols=[src["ids"][layer,m["methods"].index(k)] for k in rules]
        cols.extend(c["ids"][index,control["methods"].index(k)] for k in comp)
        assert np.array_equal(src["ids"][layer,:3],c["ids"][index,:3])
        values=answers(cols)
        how="Change only the MLP write and keep the residual skip." if site=="M20" else "Replace the entire state after block 20."
        z=packed("A withheld factorization",title+" · "+site,path,cases,[[x[0]] for x in values],obs,
                 [*rules.values(),*comp.values()],values,
                 how+" The equations used for the fit exclude both orders of the high digits. The last four rows add just one part of the product correction to the additive fit.",
                 "factorization",cases.index([23,6]))
        z.update(other=other,defaultAll=True,paths=[path,alt])
        assert len(z["exceptions"])==14
        book.pages.append(z)

def maps(book,tag,title):
    path,m,src=load("common",tag)
    alt,d,redirect=load("redirect",tag)
    assert m["questions"]==d["questions"] and m["rows"]==d["rows"]
    rows=m["rows"]
    gold=[[n*b,n*e] for n,b,e in rows]
    ordinary=src["ordinary_ids"][:,m["ordinary"].index("base")]
    old={tuple(t):numeral(y) for t,y in zip(m["questions"],ordinary,strict=True)}
    base=[[old[n,b],old[n,e]] for n,b,e in rows]
    pair=src["swap_ids"][:,m["swap"].index("78")]
    assert np.array_equal(pair,redirect["swap_ids"][:,d["swap"].index("pair")])
    a={"7":"H7 alone","8":"H8 alone","78":"Both heads","78_one_common":"Shared part",
       "78_one_rest":"Remainder","78_one_common_size":"Shared part at full length","78_one_rest_size":"Remainder at full length"}
    b={"11_native":"H11 at its own weight","11_pool":"H11 at pooled weight","11_equal":"H11 at full length",
       "10_equal":"H10 at full length","13_equal":"H13 at full length","13_negative":"H13 reversed at full length",
       "axis_pool":"Map from H9–H13 at pooled weight"}
    cols=[src["swap_ids"][:,m["swap"].index(k)] for k in a]
    cols.extend(redirect["swap_ids"][:,d["swap"].index(k)] for k in b)
    start=rows.index([34,6,3])
    page=packed("Changing the output map",title,path,rows,base,gold,[*a.values(),*b.values()],answers(cols),
                "At each prediction, change the multiplier value at block 16. Pooled uses the sum of H7 and H8 attention weights. Full length matches the size of the two-head change. The recipient keeps its ordinary attention write.",
                "write",start)
    page["paths"].append(alt)
    assert page["correct"][2:5]==([2003,1907,0] if tag=="original" else [2055,1952,0])
    book.pages.append(page)
    if book.partial and not (ROOT/f"decoder/data/digit_space_{tag}.npz").exists():return
    trial,p,ar=load("digit_space",tag)
    assert rows==p["rows"] and np.array_equal(ar["swap_ids"][:,1,1],pair)
    method={"Original":"Original M20 write","Changed":"Full M20 change",
            "First8 Part":"Eight directions","First8 Rest":"Remaining directions",
            "First8 Length":"Eight at full length","First8 Other":"Remainder at full length",
            "High Part":"High product · eight","Tens Part":"Tens digit · eight",
            "Interaction Part":"Interactions without labels · eight","Raw Part":"Centered writes · eight"}
    for mode,note in [("Edited","All other computations keep the H7 and H8 edit."),
                      ("Ordinary","All other computations use the original multiplier.")]:
        cols=[ar["swap_ids"][:,p["modes"].index(mode),p["methods"].index(k)] for k in method]
        z=packed("Eight directions at M20",title+" · "+mode,trial,rows,base,gold,list(method.values()),answers(cols),
                 "Change the MLP write at the equals sign. Eight directions come from predicting the effect of the leading digit on separate development questions. "+note,
                 "write",start)
        z["paths"].append(path)
        book.pages.append(z)
    if book.partial and not (ROOT/f"decoder/data/trace_scalar_{tag}.npz").exists():return
    trace(book,tag,title,rows,base,gold,path,trial,ar["swap_ids"][:,1,0])

def trace(book,tag,title,rows,base,gold,baseline,space,restore):
    cache,keys,out=load("after_m20",tag)
    path,m,channels=load("trace_scalar",tag)
    assert m["rows"]==rows==keys["rows"] and m["components"]==["Skip","3533","Remainder"]
    assert m["sources"]==["G","V","W"] and m["cells"][0]==3533
    with np.load(ROOT/path) as f:
        changes=f["activations"][:,:2,0].astype(float).round(3).tolist()
    cache_rows=out["ids"][:,0]
    q=channels["ids"][:,0]
    assert np.array_equal(q[:,0],cache_rows[:,0]) and np.array_equal(q[:,7],cache_rows[:,18])
    labels=["Restore M20 before generating","New first digit alone","All later heads","Three heads at all steps",
            "All except the three heads","Three heads at the tens step","Skip alone","Channel 3533 alone",
            "Other channels alone","All except 3533","Eight directions via the three heads","Remainder via the three heads"]
    cols=[restore,*[cache_rows[:,k] for k in (0,15,2,13,18)],*[q[:,k] for k in (1,2,4,5)],
          out["ids"][:,1,25],out["ids"][:,2,25]]
    p=packed("From M20 to the tens digit",title,path,rows,base,gold,labels,answers(cols),
             "Change the multiplier reads of H7 and H8. The first row restores the original M20 write at the equals sign. All other rows begin with the first token actually generated by the full edit.",
             "write",rows.index([41,5,7]))
    matrix=np.array([[0 if (x:=numeral(a)) is None else x+1 for a in group] for group in q[:,:8]])
    common=[]
    for i,(a,b) in enumerate(gold):
        if a//100==b//100==restore[i,0]-15==q[i,0,0]-15 and a//10%10!=b//10%10 and a%10!=b%10:
            common.append("agree")
        elif (a-b)*(a//10%10-b//10%10)<0:common.append("opposed")
        else:common.append("other")
    p.update(paths=[space,cache,path,baseline],
             entry="scalar",score="product",sites=["Residual skip","Channel 3533","Other M22 channels"],
             matrix=codebook(matrix),group=common,activation=changes,lead=(q[:,0,0]-15).tolist(),
             presets=[["All",7],["Channel only",2],["Except 3533",5],["None",0]],
             matrixTitle="Where does the change from M20 reach the next digit?",
             matrixNote="Only H0, H4 and H6 in block 22 read the new state at the equals sign, only while choosing the tens digit. Select which effects to pass on.")
    assert p["correct"][:8]==([377,1734,2003,1954,1772,1954,1882,1849] if tag=="original" else
                               [391,1812,2055,1994,1839,1994,1928,1893])
    book.pages.append(p)

def limit(book,tag,title):
    paths=[f"decoder/data/{name}_{tag}.npz" for name in ("envelope","lastpaths","digit_space")]
    if book.partial and not all((ROOT/p).exists() for p in paths):return
    with np.load(ROOT/paths[0]) as f,np.load(ROOT/paths[1]) as g,np.load(ROOT/paths[2]) as d:
        meta=json.loads(f["meta"].item())
        rows=meta["questions"]
        sources=meta["dev"]+rows
        raw=g["top"][...,0]-15
        assert raw.min()>=0 and raw.max()<=9 and raw.shape==(398,608,5)
        assert np.array_equal(raw[:,:,4]+15,f["winners"])
        assert np.array_equal(g["values"],f["values"])
        base=json.loads(d["meta"].item())["questions"]
        ordinary=d["class_ids"][[base.index(q) for q in rows],0]
        assert np.array_equal(ordinary[:,:2],f["first"][210:])
        exceptions={str(i):[numeral(ids)] for i,ids in enumerate(ordinary) if numeral(ids)!=rows[i][0]*rows[i][1]}
        first=rows.index([44,4])
        selected=sources.index([51,6])
        x=f["values"]
        reorder=x.argsort()
        starts=[]
        # Store just the positions at which a predicted digit changes.
        for answers in raw[:,reorder]:
            runs=[]
            for col in answers.T:
                idx=np.r_[0,1+np.flatnonzero(np.diff(col))]
                assert np.array_equal(np.repeat(col[idx],np.diff(np.r_[idx,len(col)])),col)
                runs.append((idx*10+col[idx]).tolist())
            starts.append(runs)
        labels=["Both outputs fixed","Attention responds","MLP responds","Attention through MLP","Both respond"]
        book.pages.append(dict(subject="Can one channel set the tens?",model=title,mode="limits",
            paths=paths,labels=labels,goals=[0]*5,correct=[0]*5,exceptions=exceptions,first=first,
            ids=[[q] for q in rows],initial=int(reorder.argsort()[selected]),levels=x[reorder].tolist(),
            levelsOf=reorder.argsort()[210:].tolist(),sources=[sources[k] for k in reorder],
            runs=starts,intercepts=f["intercept"].tolist(),slope=f["direction"].tolist(),
            initialDigits=(ordinary[:,:2]-15).tolist(),
            note="Replace channel 3533 in the block 22 MLP at the second prediction. Try all 608 values from ordinary questions. Each row controls what can respond in block 23."))

def extend(book,model):
    for tag,name in (("original","Original"),("new","Fresh")):
        title=model+" · "+name
        maps(book,tag,title)
        limit(book,tag,title)
        holdout(book,tag,title)

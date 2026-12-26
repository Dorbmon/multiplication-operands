"""Recount the projection, redirection and held-out factorization runs offline."""
from ast import literal_eval
import json
from pathlib import Path
from struct import iter_unpack
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
TAGS=("original","new")
STUDIES=("common","redirect","factorizations","witnesses","balance","neutral","digit_space","after_m20",
         "trace_scalar","order","envelope","lastpaths")
FILES=[f"decoder/data/{s}_{t}.npz" for s in STUDIES for t in TAGS]
TABLES=["common_baseline","common_split","common_ordinary","redirect_single","redirect_pairs",
        "factors_scoreO","factors_scoreN","neutral_scores","neutral_repeated","digit_space_classes","digit_space_focus",
        *["after_m20_focus"+x for x in "ON"],
        "trace_cells","trace_direction","trace_opposing",*["trace_focus"+x for x in "ON"],
        "order_signs","order_shared","order_outO","order_outN",
        "envelope_digits","envelope_paths","envelope_margin","envelope_slope","envelope_coverage",
        *["balance_score"+x+y for x in "ON" for y in ("M20","S20")],
        *["witness_match"+x for x in "ON"],*["witness_change"+x for x in "ON"]]

def keep(name):
    if "lastpaths_" in name:return ("meta.npy","top.npy")
    if "envelope_" in name:return ("meta.npy","values.npy","intercept.npy","direction.npy","winners.npy")
    if "order_" in name:return ("meta.npy","ids.npy","activations.npy","digits.npy")
    if "trace_scalar" in name:return ("meta.npy","ids.npy","activations.npy")
    if "after_m20" in name:return ("meta.npy","restore.npy","ids.npy")
    if "digit_space" in name:return ("meta.npy","swap_ids.npy","class_ids.npy")
    if any(study in name for study in ("common","redirect")):return ("meta.npy","swap_ids.npy","ordinary_ids.npy")
    return ("meta.npy","ids.npy")

def read(study,tag):
    name=f"decoder/data/{study}_{tag}.npz"
    assert name in FILES
    data={}
    with ZipFile(ROOT/name) as z:
        for item in keep(name):
            with z.open(item) as f:
                assert f.read(8)==b"\x93NUMPY\x01\x00"
                h=literal_eval(f.read(int.from_bytes(f.read(2),"little")).decode("ascii"))
                assert not h["fortran_order"]
                key=item[:-4]
                if key=="meta":
                    assert h["descr"].startswith("<U") and h["shape"]==()
                    data[key]=json.loads(f.read().decode("utf-32-le"))
                elif study in ("envelope","lastpaths"):
                    shapes={"values":((608,),"f"),"intercept":((398,10),"d"),"direction":((10,),"d"),
                            "winners":((398,608),"i"),"top":((398,608,5,2),"i")}
                    size,code=shapes[key]
                    assert h["shape"]==size and h["descr"]=={"i":"<i4","f":"<f4","d":"<f8"}[code]
                    if key=="top":
                        rec=list(iter_unpack("<i4xi4xi4xi4xi4x",f.read()))
                        assert len(rec)==398*608
                        data[key]=[rec[i:i+608] for i in range(0,len(rec),608)]
                    else:
                        rec=list(iter_unpack("<"+str(size[-1])+code,f.read()))
                        data[key]=rec[0] if len(size)==1 else rec
                        assert len(data[key])==size[0]
                else:
                    real=key in ("activations","digits")
                    width=10 if key=="digits" else 4
                    assert h["descr"]==("<f4" if real else "<i4") and h["shape"][-1]==width
                    raw=f.read()
                    sizes=h["shape"][:-1]
                    records=list(iter_unpack("<"+str(width)+("f" if real else "i"),raw))
                    for width in sizes[:0:-1]:
                        assert len(records)%width==0
                        records=[records[i:i+width] for i in range(0,len(records),width)]
                    assert len(records)==sizes[0]
                    data[key]=records
    assert data["meta"]["tag"]==tag
    return data

def table(name):
    assert name in TABLES
    src=(ROOT/"tables"/(name+".tex")).read_text().splitlines()
    return [[v.strip() for v in row.rstrip(" \\").split("&")] for row in src]

def label(n):
    return tuple([15+int(d) for d in str(n)]+[198])

def equal(y,n):
    want=label(n)
    return y[:len(want)]==want

def balance(tag):
    data=read("balance",tag)
    meta=data["meta"]
    pairs=[meta["questions"][i] for i in meta["ids"]]
    assert len(pairs)==320
    for site,arr in zip(meta["sites"],data["ids"],strict=True):
        rows=table("balance_score"+tag[0].upper()+site)
        for name,outputs,row in zip(meta["methods"],arr,rows,strict=True):
            assert name==" ".join(x for x in row[:3] if x!="--")
            correct=[equal(y,n*b) for y,(n,b) in zip(outputs,pairs,strict=True)]
            top=[y[0]==label(n*b)[0] for y,(n,b) in zip(outputs,pairs,strict=True)]
            assert list(map(int,row[3:5]))==[sum(top),sum(correct)]
            if name=="Answer Within Add":within=sum(correct)
            if name=="Answer Across Add":print(" ",site,"within answer and complement",within,sum(correct))

def witnesses(tag):
    data=read("witnesses",tag)
    meta=data["meta"]
    pairs=[meta["questions"][i] for i in meta["ids"]]
    opts=[(i,j) for i in range(1,10) for j in range(i,10)]
    results={}
    for rule,arr in zip([(s,k) for s in meta["sites"] for k in meta["methods"]],data["ids"],strict=True):
        ok=near=change=trials=twice=both=0
        for i,(n,b) in enumerate(pairs):
            a,u=divmod(n,10)
            pool=[pair for pair in opts if pair!=tuple(sorted((a,b)))]
            assert meta["source"][i//10]==list(map(list,pool))
            w,=[j for j,(c,d) in enumerate(pool) if c*d==a*b]
            alt=min((abs(c*d-a*b),c*d,j) for j,(c,d) in enumerate(pool) if j!=w)[2]
            ok+=equal(arr[w+1][i],n*b)
            near+=equal(arr[alt+1][i],n*b)
            count={}
            for j,(c,d) in enumerate(pool):
                q=c*d
                target=10*q+u*b
                if not u or {a,b}&{c,d} or min(n*b,target)<100:continue
                if len({target,n*b,10*q+u*c,10*q+u*d})!=4-int(c==d):continue
                trials+=1
                hit=equal(arr[j+1][i],target)
                change+=hit
                count.setdefault(q,[]).append(hit)
            for z in count.values():
                if len(z)==2:
                    twice+=1
                    both+=all(z)
        results[rule]=(ok,near,trials,change,twice,both)
    for k in ("match","change"):
        for r in table("witness_"+k+tag[0].upper()):
            values=results[tuple(r[1:3])]
            if r[3]=="Near":assert [int(r[5]),int(r[6])]==list(values[:2])
            if r[3]=="Strict":assert [int(r[j]) for j in (4,5,9,12)]==list(values[2:])
    print("  M20 fit, exact and nearest source, strict n and hits, paired n and hits",*results["M20","Fit"])

def backgrounds(tag,verify=True):
    data=read("neutral",tag)
    m=data["meta"]
    assert len(m["rows"])==539 and len(m["questions"])==261 and len(data["ids"])==262
    names={"Four":"b4","Eight":"b8","16":"all_only16","Except 16":"all_drop16",
           "90":"p95000","286":"p99000","Except H7":"all_no7","Except H8":"all_no8",
           "None":"constant","All":"all","Except both":"all_no78","40":"p90000",
           "16 + two":"all_only16_pair","Eight + two":"b8_pair","Eight + early":"b8_early"}
    assert sorted(names.values())==sorted(m["names"])
    # Exclude the very same three development questions in both layouts.
    demos=[[21,4],[58,6],[87,3]]
    shown=[]
    for text in m["prefix"].splitlines():
        expr,result=text.split("=")
        n,b=map(int,expr.split("*"))
        assert n*b==int(result) and [n,b] not in m["rows"]
        shown.append([n,b])
    if tag=="new":assert sorted(shown)==demos
    indices=[m["questions"].index(q) for q in demos]
    assert indices==sorted(indices)
    results={}
    repeated={}
    for name,key in names.items():
        j=m["names"].index(key)
        series=[{i for i,(y,(n,b)) in enumerate(zip(arr[j],m["rows"],strict=True)) if equal(y,n*b)}
                for arr in data["ids"]]
        z=list(map(len,series[1:]))
        results[name]=list(map(str,[len(series[0]),f"{sum(z)/261:.1f}",min(z),max(z),
                        len(set.union(*series[1:])),len(set.intersection(*series[1:]))]))
        kept=[s for i,s in enumerate(series[1:]) if i not in indices]
        sizes=list(map(len,kept))
        assert len(sizes)==258
        row=[f"{sum(sizes)/258:.1f}",min(sizes),max(sizes),len(set.intersection(*kept))]
        for i,(n,b) in zip(indices,demos,strict=True):
            row.extend((z[i],sum(equal(y,n*b) for y in data["ids"][i+1][j])))
        repeated[name]=list(map(str,row))
    if verify:
        rows={k:v for t,k,_,*v in table("neutral_scores") if t==tag[0].upper()}
        for name,v in results.items():assert v==rows[name][:6]
        assert repeated=={k:v for t,k,*v in table("neutral_repeated") if t==tag[0].upper()}
    print("  Four, 16 and except 16 mean vs average",*[results[k][:2] for k in ("Four","16","Except 16")])

def digit(tag):
    data=read("digit_space",tag)
    m=data["meta"]
    arr=data["class_ids"]
    clean={(n,b) for x,(n,b) in zip(arr,m["questions"],strict=True) if equal(x[0],n*b)}
    def stop(z):return z[:z.index(198)+1] if 198 in z else z
    for t,gate,which,scale,*v in table("digit_space_classes"):
        if t!=tag[0].upper():continue
        start=1+9*m["scales"].index(float(scale))
        sums=[0]*6
        for (n,b),answers in zip(m["questions"],arr,strict=True):
            if gate=="Clean" and (n,b) not in clean:continue
            valid={label(n*j) for j in range(1,10)}
            orig=stop(answers[0])
            for k,y in enumerate(answers[start:start+9],16):
                if k==orig[0]:continue
                possible=any(y[0]==k for y in valid)
                if which!="Every" and (which=="Possible")!=possible:continue
                z=stop(y)
                tests=[1,z[0]==k,z[0]==k and z[1:]==orig[1:] and z[-1]==198,
                       z==orig and z[-1]==198,z in valid,z[0]==k and z in valid]
                sums=[a+b for a,b in zip(sums,tests)]
        assert list(map(int,v))==sums,(v,sums)
    for t,mode,k,size,*v in table("digit_space_focus"):
        if t!=tag[0].upper():continue
        ids=[i for i,(n,b,d) in enumerate(m["rows"]) if (n,b) in clean and (n,d) in clean and
             (k=="Eligible" or (k=="Different")==((n*b)//100!=(n*d)//100))]
        assert len(ids)==int(size)
        counts=[]
        for name in ("Original","Changed","First8 Part","First8 Rest"):
            target=[label(m["rows"][i][0]*m["rows"][i][2]) for i in ids]
            trials=[data["swap_ids"][i][m["modes"].index(mode)][m["methods"].index(name)] for i in ids]
            counts.extend([sum(z[0]==y[0] for z,y in zip(target,trials)),sum(z==y for z,y in zip(target,trials))])
        assert list(map(int,v))==counts
        if mode=="Edited" and k=="Eligible":print("  M20 original, changed, eight directions, rest",*counts[1::2])
    return data,clean

def after(tag,previous,clean):
    data=read("after_m20",tag)
    m=data["meta"]
    p=previous["meta"]
    assert m["rows"]==p["rows"] and len(m["rows"])==2510 and m["sources"]==["G","V","W"]
    assert m["methods"][:16]==[str(i) for i in range(16)]
    assert m["methods"][24:]==["shared"+str(i) for i in (0,2,13,15)]
    t=table("after_m20_focus"+tag[0].upper())
    masks={k:[] for k in ("All","Eligible","Strict","Agree")}
    targets=[]
    for i,((n,b,d),group,f,old) in enumerate(zip(m["rows"],data["ids"],data["restore"],previous["swap_ids"],strict=True)):
        y=label(n*d)
        targets.append(y)
        values=old[p["modes"].index("Edited")]
        assert f==values[p["methods"].index("Original")]
        g=values[p["methods"].index("Changed")]
        for trial,key in zip(group,("Changed","First8 Part","First8 Rest"),strict=True):
            assert trial[15]==values[p["methods"].index(key)]
            assert all(a[0]==trial[15][0] for a in trial[:24])
            assert all(a[0]==g[0] for a in trial[24:])
            if trial[15][0]==f[0]:assert trial[0]==f
            if trial[15][0]==g[0]:assert trial[24:]==[trial[j] for j in (0,2,13,15)]
            if g[0]==f[0]:assert trial[24]==f
        masks["All"].append(i)
        if (n,b) not in clean or (n,d) not in clean:continue
        masks["Eligible"].append(i)
        original=label(n*b)
        if y[0]!=original[0] or any(y[j]==original[j] for j in (1,2)):continue
        masks["Strict"].append(i)
        if g[0]==f[0]==y[0]:masks["Agree"].append(i)
    assert len(t)==12
    for name,src,*v in t:
        rows=masks[name]
        count=sum(data["restore"][i]==targets[i] for i in rows)
        j=m["sources"].index(src)
        results=[sum(data["ids"][i][j][k]==targets[i] for i in rows) for k in (0,2,13,15,24,25,26,27)]
        assert [len(rows),count,*results]==list(map(int,v))
        if name=="Eligible":print("  M20",src,"G first token, no read, three, rest, all",*results[-4:])
    return data,masks,targets

def trace(tag,baseline,masks,targets):
    data=read("trace_scalar",tag)
    m=data["meta"]
    assert m["rows"]==baseline["meta"]["rows"] and m["sources"]==["G","V","W"]
    assert m["components"]==["Skip","3533","Remainder"] and m["variants"][:8]==list(map(str,range(8)))
    slopes=[sum((d-4.5)*v for d,v in enumerate(col))/82.5 for col in zip(*m["scores"],strict=True)]
    order=sorted(range(4864),key=lambda x:-abs(slopes[x]))
    assert m["cells"]==[3533]+[x for x in order if x!=3533][:3]
    for j,row in enumerate(table("trace_cells")):
        x=m["cells"][j]
        assert [j,x,order.index(x)+1]==list(map(int,row[:3])) and abs(float(row[3])-slopes[x])<=.0000051
    for answers,ref in zip(data["ids"],baseline["ids"],strict=True):
        for group,original in zip(answers,ref,strict=True):
            assert group[0]==original[24] and all(v[0]==group[0][0] for v in group)
            if original[18][0]==group[0][0]:assert original[18]==group[7]
    for name,key,size,*row in table("trace_focus"+tag[0].upper()):
        ids=masks[name]
        j=m["sources"].index(key)
        z=[sum(data["ids"][i][j][k]==targets[i] for i in ids) for k in range(8)]
        assert len(ids)==int(size) and list(map(int,row[:8]))==z
        if key=="G":print(" ",name,"skip, 3533 and other channels in mask order",*z)
    for t,name,key,cell,*row in table("trace_direction"):
        if t!=tag[0].upper():continue
        j=m["sources"].index(key)
        c=m["cells"].index(int(cell))
        slope=slopes[int(cell)]
        a=b=d=e=ties=0
        for i in masks[name]:
            n,x,r=m["rows"][i]
            v=data["activations"][i]
            delta=(n*r//10)%10-(n*x//10)%10
            assert delta
            effect=delta*slope*(v[j+1][c]-v[0][c])
            a+=delta>0
            b+=delta>0 and effect>0
            d+=delta<0
            e+=delta<0 and effect>0
            ties+=effect==0
        assert list(map(int,row))==[a+d,a,b,d,e,ties,b+e]
    idx={tuple(z):i for i,z in enumerate(m["rows"])}
    for t,name,kind,key,*row in table("trace_opposing"):
        if t!=tag[0].upper():continue
        j=m["sources"].index(key)
        ids={}
        for i in masks["Eligible"]:
            n,x,r=m["rows"][i]
            a=n*x
            b=n*r
            delta=b//10%10-a//10%10
            if delta==0:continue
            if ("Same" if a//100==b//100 else "Aligned" if delta*(r-x)>0 else "Opposed")!=kind:continue
            seq=data["ids"][i][j]
            if name=="Lead" and seq[0][0]!=label(b)[0]:continue
            v=data["activations"][i]
            ids[i]=(delta*(v[0][0]-v[j+1][0]),idx[n,r,x],seq[2]==label(b),seq[0]==label(b))
        pairs=[(i,r) for i,(_,r,_,_) in ids.items() if i<r and r in ids]
        expected=[len(ids),sum(x[0]>0 for x in ids.values()),sum(x[0]==0 for x in ids.values()),
                  len(pairs),sum(ids[i][0]>0 and ids[r][0]>0 for i,r in pairs),
                  sum(a and not b for _,_,a,b in ids.values()),sum(b and not a for _,_,a,b in ids.values())]
        assert expected==list(map(int,row[:5]+row[-2:]))
    return m["questions"],slopes,m["cells"]

def order(tag,questions,slopes,cells):
    from itertools import combinations
    trial=read("order",tag)
    meta=trial["meta"]
    assert meta["questions"]==questions and meta["cells"]==cells and meta["masks"]==["0","2","5","7"]
    assert len(trial["ids"])==len(trial["activations"])==23184
    p=[n*b for n,b in questions]
    ids={(i,j) for i,j in combinations(range(539),2) if p[i]//100==p[j]//100>0
         and all(x!=y for x,y in zip(questions[i],questions[j]))}
    assert len(ids)==len(meta["pairs"])==11592 and {tuple(sorted(r)) for r in meta["pairs"]}==ids
    baseline=read("digit_space",tag)["class_ids"]
    lead=tag[0].upper()
    lines={tuple(x[:3]):x[3:] for x in table("order_signs")}
    tokens={tuple(x[:3]+x[4:5]):x[5:] for x in table("order_out"+lead)}
    sets={}
    for i,(a,b) in enumerate(meta["pairs"]):
        n,r=questions[a]
        m,s=questions[b]
        assert (p[a],r)<(p[b],s)
        if p[a]==p[b]:kind="Equal"
        elif p[a]//10==p[b]//10:kind="Units"
        else:kind="Left" if r>s else "Right" if n>m else "Both"
        clean=all(equal(baseline[k][0],p[k]) for k in (a,b))
        effects=[]
        for h,(x,y) in enumerate(((a,b),(b,a))):
            values=trial["ids"][2*i+h]
            assert values[0]==baseline[x][0] and all(v[0]==values[0][0] for v in values)
            start,end=trial["activations"][2*i+h]
            signs=[(end[j]-start[j])*slopes[c]*(1-2*h) for j,c in enumerate(cells)]
            target=label((p[y]//10)*10+p[x]%10)
            digits=trial["digits"][2*i+h]
            assert [v[1]-15 for v in values]==[d.index(max(d)) for d in digits]
            margins=[v[p[y]//10%10]-v[p[x]//10%10] for v in digits]
            effects.append((signs,[v[1]==target[1] for v in values],[v==target for v in values],margins))
        for panel in (("All","Clean") if clean else ("All",)):
            sets.setdefault((panel,kind),{})[i]=effects
    shared={}
    for (panel,kind),records in sets.items():
        signs=[(x[0],y[0]) for x,y in records.values()]
        totals=[len(signs),sum(x[0]>0 for x,y in signs),sum(y[0]>0 for x,y in signs),
                sum(min(x[0],y[0])>0 for x,y in signs),sum(max(x[0],y[0])<0 for x,y in signs),
                sum(x[0]==0 or y[0]==0 for x,y in signs)]
        row=lines[lead,panel,kind]
        assert list(map(int,row[:6]))==totals
        assert list(map(int,row[7:]))==[sum(min(x[j],y[j])>0 for x,y in signs) for j in (1,2,3)]
        if panel=="Clean":
            shared[kind]=(set(records),{i for i,(x,y) in records.items() if min(x[0][0],y[0][0])>0})
            if kind in ("Left","Right"):print("  Opposing factors",kind,totals[3],"of",totals[0])
        if kind in ("Equal","Units"):continue
        for j,base,k in ((1,0,"C"),(2,0,"Rest"),(3,0,"All"),(3,2,"C last")):
            counts=[]
            for ix in (1,2):
                outcomes=[(x[ix][j],y[ix][j]) for x,y in records.values()]
                counts.extend([sum(sum(q) for q in outcomes),sum(all(q) for q in outcomes)])
            scores=[[r[3][j]-r[3][base] for r in pair] for pair in records.values()]
            n=sum(sum(d>0 for d in v) for v in scores)
            y=sum(min(v)>0 for v in scores)
            z=sum(max(v)<0 for v in scores)
            result=tokens[lead,panel,kind,k]
            assert abs(sum(map(sum,scores))/(2*len(scores))-float(result[0]))<.000501
            assert [n,y,z,*counts]==list(map(int,result[1:]))
            if panel=="Clean" and k=="C":print(" ",kind,"both margins rise, both tens swap",y,counts[1])
    shared["coverage"]=limits(tag,questions,trial,sets)
    return shared


def limits(tag,questions,trial,sets):
    """Use exact fractions of the archived floats for the ten score lines."""
    from bisect import bisect_left
    from fractions import Fraction
    from statistics import median
    run=read("envelope",tag)
    last=read("lastpaths",tag)
    lead=tag[0].upper()
    pos=[i for i,(n,b) in enumerate(questions) if n*b>=100]
    assert len(pos)==398
    assert last["meta"]["questions"]==run["meta"]["questions"]==[questions[i] for i in pos]
    assert run["meta"]["cell"]==last["meta"]["cell"]==3533
    mapped={p:k for k,p in enumerate(pos)}
    levels=list(map(Fraction,run["values"]))
    sorted_values=sorted(levels)
    slope=list(map(Fraction,run["direction"]))
    assert len(set(slope))==10
    assert table("envelope_slope")==[[f"{float(s):.5f}" for s in slope]]
    def lines(k):
        intercept=list(map(Fraction,run["intercept"][k]))
        x=levels[210+k]
        row=[]
        for j in range(10):
            cuts={t:x+(intercept[t]-intercept[j])/(slope[j]-slope[t]) for t in range(10) if t!=j}
            lo=max((q for t,q in cuts.items() if slope[j]>slope[t]),default=-float("inf"))
            hi=min((q for t,q in cuts.items() if slope[j]<slope[t]),default=float("inf"))
            a=bisect_left(sorted_values,lo)
            row.append((a<len(sorted_values) and sorted_values[a]<=hi,
                        max(sorted_values[0],lo)<=min(sorted_values[-1],hi),lo<=hi))
        return row
    bounds=[lines(i) for i in range(398)]
    take=[]
    for k,row in enumerate(last["top"]):
        assert tuple(item[-1] for item in row)==run["winners"][k]
        assert len(set(row[k+210]))==1
        seen=[set(v) for v in zip(*row,strict=True)]
        joint=[{v[t] for v in row if v[t]==v[-1]} for t in range(5)]
        take.append((seen,joint,set(run["winners"][k][:210])))
    scores=[]
    gains=[]
    combined={**sets["Clean","Left"],**sets["Clean","Right"]}
    targets=[]
    for p,pair in combined.items():
        a,b=trial["meta"]["pairs"][p]
        for (i,j),(_,hit,_,margin) in zip(((a,b),(b,a)),pair,strict=True):
            k,z=mapped[i],mapped[j]
            n,r=questions[j]
            digit=n*r//10%10
            targets.append((i,digit))
            y=15+digit
            seen,joint,dev=take[k]
            assert run["winners"][z][210+z]==y
            scores.append((digit,hit[1],run["winners"][k][210+z]==y,y in dev,y in seen[-1],
                           *bounds[k][digit],*[y in v for v in seen],*[y in v for v in joint]))
            if margin[1]>margin[0]:gains.append((-margin[0],margin[1]-margin[0],margin[1],hit[1]))
    misses=[m for _,_,m,hit in gains if not hit]
    row=[str(len(scores)),str(len(gains)),str(len(misses)),str(sum(z<0 for z in misses)),
         str(misses.count(0)),str(sum(z>0 for z in misses)),f"{median(q[0] for q in gains):.2f}",
         f"{median(q[1] for q in gains):.2f}"]
    assert [lead,*row] in table("envelope_margin")
    pairs=[tuple(a and b for a,b in zip(*scores[k:k+2],strict=True)) for k in range(0,len(scores),2)]
    for t,group,*row in table("envelope_digits"):
        if t!=lead:continue
        if group=="Pairs":items=pairs
        elif group=="All":items=scores
        elif group=="Ends":items=[x for x in scores if x[0] in (0,9)]
        elif group=="Inside":items=[x for x in scores if 0<x[0]<9]
        else:items=[x for x in scores if x[0]==int(group)]
        result=[len(items),*[sum(x[j] for x in items) for j in range(1,8)],
                sum(x[4] and not x[7] for x in items)]
        assert result==list(map(int,row))
        if group=="Pairs":print("  Both ways, pairs, path, donor, dev, all, direct sample, range, real, outside",*result)
    for t,group,arm,*row in table("envelope_paths"):
        if t!=lead or arm=="Stable":continue
        items=pairs if group=="Pairs" else scores
        if arm!="Any":items=[x for x in items if x[4]]
        if arm in ("Outside","Together"):items=[x for x in items if not x[7]]
        start=13 if arm in ("Same","Together") else 8
        assert [len(items),*[sum(x[j] for x in items) for j in range(start,start+5)]]==list(map(int,row))
    def classes(keys,values):
        return [{k for k,x in zip(keys,values,strict=True) if fn(x)} for fn in (
            lambda x:True,lambda x:x[4],lambda x:x[4] and not x[7],
            lambda x:x[4] and not x[7] and x[15],lambda x:x[4] and not x[7] and x[14])]
    return classes(combined,pairs)+classes(targets,scores)

def swaps(study,tag):
    data=read(study,tag)
    meta=data["meta"]
    rows=[(n,b) for n in range(10,100) if n//10 not in (2,5,8)
           for b in range(1,10) if (n,b)!=(67,5)]
    assert meta["questions"]==list(map(list,rows))
    pool=set(rows)
    grid=[(n,b,d) for n,b in rows for d in range(1,10)
          if (n,d) in pool and min(n*b,n*d)>=100 and d!=b]
    assert meta["rows"]==list(map(list,grid)) and len(grid)==2510
    gold=[label(n*d) for n,b,d in grid]
    original=[label(n*b) for n,b,d in grid]
    ordinary={name:{p for p,y in zip(rows,seq,strict=True) if y[:len(label(p[0]*p[1]))]==label(p[0]*p[1])}
              for name,seq in zip(meta["ordinary"],zip(*data["ordinary_ids"],strict=True),strict=True)}
    intact=ordinary["pair" if study=="redirect" else "base"]
    mask={i for i,(n,b,d) in enumerate(grid) if (n,b) in intact and (n,d) in intact}
    scores={}
    for key,seq in zip(meta["swap"],zip(*data["swap_ids"],strict=True),strict=True):
        hits={i for i,x in enumerate(seq) if x==gold[i]}
        stay={i for i,x in enumerate(seq) if x==original[i]}
        scores[key]=(len(hits),len(hits&mask),len(stay&mask))
    return len(mask),{k:len(q) for k,q in ordinary.items()},scores

def factors(tag):
    data=read("factorizations",tag)
    meta=data["meta"]
    grid=[[10*a+u,b] for a in range(1,10) for b in range(1,10) for u in range(10)]
    assert grid==meta["questions"]
    pairs={}
    for a in range(1,10):
        for b in range(a,10):pairs.setdefault(a*b,set()).add((a,b))
    assert sum(len(v) for v in pairs.values() if len(v)>1)==18
    chosen=[i for i,(n,b) in enumerate(grid) if len(pairs[(n//10)*b])>1]
    assert len(chosen)==320 and set(meta["ids"])==set(chosen)
    goal=[label(grid[i][0]*grid[i][1]) for i in meta["ids"]]
    scores={}
    for layer,arrays in zip(meta["active"],data["ids"],strict=True):
        for key,seq in zip(meta["methods"],arrays,strict=True):
            assert len(seq)==320
            scores[layer,key]=[sum(y[0]==g[0] for y,g in zip(seq,goal)),
                               sum(y[:len(g)]==g for y,g in zip(seq,goal))]
    return scores

def check():
    shared=[]
    for t in TAGS:
        key=t[0].upper()
        n,accuracy,counts=swaps("common",t)
        n2,correct,result=swaps("redirect",t)
        f=factors(t)
        assert n==n2 and accuracy["base"]==correct["pair"] and correct["base"]==accuracy["78"]
        assert result["pair"]==counts["78"]
        print(t,n,"pair, shared, rest",*[counts[k][1] for k in ("78","78_one_common","78_one_rest")])
        print("  H11 with own and pooled coefficients",result["11_native"][1],result["11_pool"][1])
        print("  M20 ordinary, additive and product",*[f["M20",k][1] for k in ("ordinary","add","product")])
        balance(t)
        witnesses(t)
        backgrounds(t)
        shared.append(order(t,*trace(t,*after(t,*digit(t)))))
        for r in table("common_split"):
            if r[0]!=key or r[2]!="Same":continue
            a=r[1]+"_one_"+r[3]
            assert list(map(int,r[5:8]+r[10:13]))==[*counts[a],*counts[a+"_size"]]
        for r in table("common_ordinary"):
            if r[0]==key:assert int(r[2])==accuracy[r[1].replace(".","_")]
        for r in table("common_baseline"):
            if r[0]==key:assert int(r[2])==n
        for r in table("redirect_single"):
            if r[0]!=key:continue
            if r[1]!="axis":assert int(r[4])==result[r[1]+"_native"][1]
            labs=[r[1]+"_"+s for s in ("pool","equal","negative")]
            assert list(map(int,r[6:]))==[result[x][1] for x in labs]+[correct[x] for x in labs]
        for r in table("redirect_pairs"):
            if r[0]==key:
                assert list(map(int,r[3:5]+r[7:9]))==[*result[r[1]+"_pool"][:2],*result[r[1]+"_equal"][:2]]
        for r in table("factors_score"+key):
            if r[3] not in ("First","Exact"):continue
            column=int(r[3]=="Exact")
            assert r[:1]==[key] and int(r[4])==320
            assert list(map(int,r[5:11]))==[f[r[1],s][column] for s in ("ordinary","add","product","other9","sum","powers")]
            nums=[f[r[1],"scramble"+str(j)][column] for j in range(32)]
            assert [min(nums),f"{sum(nums)/32:.1f}",max(nums)]==[int(r[11]),r[12],int(r[13])]
    for kind,*row in table("order_shared"):
        (m,x),(n,y)=[v[kind] for v in shared]
        eligible=m&n
        assert list(map(int,row))==[len(z) for z in (eligible,eligible&x,eligible&y,x&y,eligible-x-y)]
    a,b=[v["coverage"] for v in shared]
    for row,items in zip(table("envelope_coverage"),(a,b,[x&y for x,y in zip(a,b,strict=True)]),strict=True):
        assert list(map(int,row[1:]))==list(map(len,items))

if __name__=="__main__":
    if not __debug__:raise SystemExit("Use Python with assertions enabled")
    check()
    print("All checked token counts agree with the tables.")

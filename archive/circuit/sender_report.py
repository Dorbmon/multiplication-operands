"""Check single-operand inputs and crosses from all five supplier groups."""
import json
import gzip
import sys

import numpy as np

from source_plan import HERE, PARTS, PREFIXES, rows
from competition_report import uncertainty
from sender_plan import MODES,CONTROL,MAIN,PAIRS,FULL_PAIR,SMALL,key,detail,enumerate_runs
from checkpoints import MODELS


def table(name,records):
    lines=[" & ".join(map(str,row))+r" \\" for row in records]
    (HERE.parent/"tables"/f"sender_{name}.tex").write_text("\n".join(lines)+"\n")


def inputs(pair):
    return [",".join(map(str,v))or "--" for v in detail(pair)]


def read(name):
    return json.loads(gzip.decompress((HERE/"data"/(name+".json.gz")).read_bytes()))


def number(x):
    return f"{x:.3f}"


def analyse(tag):
    source=read("sources_"+tag)
    data=read("senders_"+tag)
    assert (data["meta"]["model"],data["meta"]["revision"])==MODELS["q25"]
    assert data["meta"]==source["meta"]
    assert data["rows"]==source["rows"]==rows(tag)
    assert data["batch"]==source["batch"] and data["tag"]==source["tag"]==tag
    assert data["prefix"]==source["prefix"]==PREFIXES[tag]
    design=enumerate_runs()
    assert data["design"]=={k:list(v) for k,v in design.items()} and len(design)==142
    n,b,m,d=np.asarray(data["rows"]).T
    y=np.stack([n*b,m*b,n*d,m*d],1)
    goal=np.stack([15+y//u%10 for u in (100,10,1)]+[np.full_like(y,198)],-1)
    assert (np.diff(np.sort(goal[:,:,:3],1),axis=1)>0).all()
    parts=data["parts"]
    obs=np.concatenate([p["observed"] for p in parts])
    assert np.array_equal(obs,np.concatenate([p["ordinary"]for p in source["parts"]]))
    ok=(obs[:,:4]==goal).all((1,2))
    restored=np.concatenate([p["answers"]for p in source["parts"]])
    ids=np.concatenate([p["ids"] for p in parts])
    assert ids.shape==(len(n),len(design),4) and np.issubdtype(ids.dtype,np.integer)
    assert ((ids>=0)&(ids<151936)).all()
    pred={k:ids[:,i]for i,k in enumerate(design)}
    matches={k:np.asarray([(a==b).all() for a,b in zip(pred[k],ref)])
             for k,ref in [("read00",obs[:,0]),("read70",obs[:,4]),("read03",obs[:,5]),
                 ("read73",obs[:,6]),("replace73",obs[:,6]),("matched73",obs[:,6]),
                 ("replace0",restored[:,list(source["plans"]).index("except20")]),
                 ("stack73",restored[:,list(source["plans"]).index("just_cross")])]}
    checks={k:(max if k in ("function","cross") else sum)(p["checks"][k]for p in parts)
            for k in parts[0]["checks"]}
    diff={k:int((~v).sum())for k,v in matches.items()}
    assert checks["function"]<.0003 and checks["cross"]<.001
    assert checks["control_ids"]==sum(diff[k]for k in ("read00","read70","read03","read73"))
    assert checks["identity"]==int((pred["replace73"]!=pred["read73"]).any(-1).sum())
    geom={}
    for k in parts[0]["geometry"]:
        g=np.concatenate([p["geometry"][k]for p in parts])
        assert g.shape==(len(n),3) and np.isfinite(g).all()
        assert (np.abs(g[:,0])<1.00001).all() and (g[:,1:]>=0).all()
        geom[k]=g[ok].mean(0).tolist()
    assert np.allclose(geom["73_actual"],(1.,1.,0.),atol=1e-5)
    win={k:(v==goal[:,3]).all(-1)for k,v in pred.items()}
    info={}
    for k,v in pred.items():
        hits=(v[:,None]==goal).all(-1)
        info[k]=dict(first=int((v[ok,0]==goal[ok,3,0]).sum()),clean=hits[ok].sum(0).tolist(),
            raw=hits.sum(0).tolist(),held=int((ok&win[k]&win["read73"]).sum()),
            same=int((ok&(v==pred["read73"]).all(-1)).sum()))
    contrasts=[]
    for op in ("read","replace","matched","start","stack"):
        for target in ("71","72","63","53","33","11"):
            contrasts.append((op+"73",op+target))
    for op in ("replace","start"):
        for pair in MAIN:
            v=op+key(pair)
            contrasts.extend([(v,op+"0"),(v,v+"_direct"),(v,v+"_direct_size"),
                              (v,v+"_other"),(v,v+"_reverse"),(v+"_left_gate",v+"_right_gate")])
    pair=uncertainty(n[ok])
    effects={a+"-"+b:pair(win[a][ok],win[b][ok])for a,b in contrasts}
    return dict(n=len(n),ok=int(ok.sum()),left=len(set(n[ok])),checks=checks,diff=diff,
                geometry=geom,arms=info,effects=effects)


def main():
    data={}
    for tag in PARTS[1:]:
        if "--partial" in sys.argv and not (HERE/"data"/f"senders_{tag}.json.gz").is_file():continue
        s=data[tag]=analyse(tag)
        print(tag,s["n"],s["ok"],s["checks"],s["diff"])
        def hits(k):return s["arms"][k]["clean"][-1]
        for pair in (FULL_PAIR,(7,1),(7,2),(6,3),(5,3),(3,3),SMALL,(1,3)):
            name=key(pair)
            print(name,[hits(op+name) for op in ("read",*MODES)],s["geometry"][name+"_actual"][:2])
        for op in ("replace","start"):
            print(op,hits(op+"0"),[(p,[hits(op+key(p)+"_"+k)for k in CONTROL]) for p in MAIN])
    assert data
    direct,paired,controls,tests,extra,geometry,checks=[],[],[],[],[],[],[]
    for tag,p in data.items():
        a=p["arms"]
        k=tag.capitalize()
        checks.append([k,p["n"],p["ok"],p["left"],f"{p['checks']['cross']:.2g}",*p["diff"].values()])
        for i in range(8):
            for j in range(4):
                name=key((i,j))
                t=a["read"+name]
                direct.append([k,*inputs((i,j)),t["first"],*t["clean"],t["raw"][-1],t["held"],t["same"]])
        for pair in PAIRS:
            q=key(pair)
            paired.append([k,*inputs(pair),*[a[op+q]["clean"][-1] for op in ("read",*MODES)],
                           *map(number,p["geometry"][q+"_actual"])])
            for op in MODES:
                t=a[op+q]
                extra.append([k,*inputs(pair),op,t["first"],*t["clean"],t["raw"][-1],t["held"],t["same"]])
        for pair in MAIN:
            q=key(pair)
            for op in ("replace","start"):
                v=op+q
                controls.append([k,op,*inputs(pair),a[op+"0"]["clean"][-1],a[v]["clean"][-1],
                        *[a[v+"_"+u]["clean"][-1]for u in CONTROL]])
            for u in CONTROL:
                geometry.append([k,*inputs(pair),u.replace("_"," "),*map(number,p["geometry"][q+"_"+u])])
        for comp,r in p["effects"].items():
            tests.append([k,*comp.replace("_"," ").split("-"),*r])
        table(tag+"_direct",[r[1:]for r in direct if r[0]==k])
        table(tag+"_effects",[r[1:]for r in tests if r[0]==k])
        for j in range(2):
            table(tag+"_more"+str(j),[r[1:]for r in extra if r[0]==k and r[3] in MODES[2*j:2*j+2]])
    for label,rows in (("paired",paired),("controls",controls),("geometry",geometry),("check",checks)):
        table(label,rows)
    (HERE/"sender_summary.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()

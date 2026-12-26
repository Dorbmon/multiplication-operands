"""Validate the two constant questions and score the full free generations."""
import json
import sys

import numpy as np

from chain import BACKGROUND, PROMPTS, PLANS
from settings import DATA, HERE, ROOT, snapshot, test
from upper_cpu import DIGEST, REV

LABELS = dict(selected="Four and six",live="Four, live",all="All, live",constant="No inputs",
              none_later="None later",rest="Other later",no22="Omit 22",no20="Omit M20",
              only20="M20 only",no_R="No R",H8="H8 for H7",add8="Add H8",no_T="No T",
              no_U="No U",keys="Keys",values="Values",cut="Cut",cut_no_T="Cut and no T",
              six_lower="Six lower")
INPUTS=test()


def label(n):
    return tuple([15+int(c) for c in str(n)]+[198])


GOALS=[label(n*b) for n,b in INPUTS]


def table(name,rows):
    lines=[" & ".join(map(str,row))+r" \\" for row in rows]
    (ROOT/"tables"/(name+".tex")).write_text("\n".join(lines)+"\n")


def count(x):
    return int(np.count_nonzero(x))


def seq(y):
    return tuple(y[:y.index(198)+1] if 198 in y else y)


def parse(g,size=539):
    a,b=np.array(g["ids"]),np.array(g["gap"])
    assert a.shape==b.shape==(size,4)
    assert np.isfinite(b).all() and (b>=0).all()
    assert np.issubdtype(a.dtype,np.integer) and (a>=0).all() and (a<151936).all()
    return list(map(seq,g["ids"]))


def same(x,y):
    return np.array([a==b for a,b in zip(x,y,strict=True)])


def score(ids,native):
    a,b,c=same(ids,GOALS),same(native,GOALS),same(ids,native)
    after=np.array([len(q)==4 for q in GOALS])
    first=np.array([q[0]==t[0] for q,t in zip(ids,GOALS,strict=True)])
    return dict(exact=count(a),first=count(first),three=count(a&after),
                gain=count(a&~b),loss=count(~a&b),both=count(a&b),
                same=count(c),errors=count(c&~a))


def controls(ids,bg):
    assert all(row==label(np.prod(BACKGROUND[bg])) for row in ids["constant"])
    for k,x in (("no_R",lambda n,b:n),("cut_no_T",lambda n,b:(n%10,b))):
        seen={}
        for z,output in zip(INPUTS,ids[k],strict=True):
            key=x(*z)
            assert seen.setdefault(key,output)==output,(z,k,key,output,seen[key])


def main():
    active=[tag for tag in PROMPTS if (DATA/("chain_"+tag+".json.gz")).exists()]
    assert active and (set(active)==set(PROMPTS) or "--partial" in sys.argv)
    out={}
    scores,repeat,examples=[],[],[]
    for tag in active:
        raw=snapshot("chain_"+tag)
        assert raw["meta"]["revision"]==REV and raw["meta"]["sha256"]==DIGEST
        assert raw["rows"]==INPUTS and raw["demonstrations"]==PROMPTS[tag]
        assert raw["plans"]==list(PLANS)
        native=parse(raw["native"])
        ok=same(native,GOALS)
        data=out[tag]=dict(native=count(ok),arms={},both={})
        print(tag,"native",count(ok))
        generated={}
        for bg in BACKGROUND:
            conditions=raw["conditions"][bg]
            assert set(conditions)==set(PLANS)
            saved={k:parse(row) for k,row in conditions.items()}
            controls(saved,bg)
            data["arms"][bg]={}
            for k in PLANS:
                v=data["arms"][bg][k]=score(saved[k],native)
                scores.append([tag.capitalize(),bg.capitalize(),LABELS[k],*[v[h] for h in (
                         "first","three","exact","both","gain","loss","same","errors")]])
            generated[bg]=saved
            view=raw["examples"][bg]
            for mode in ("6666","3333"):
                ref=INPUTS.index([34,int(mode[0])])
                assert parse(view[mode],1)[0]==saved["selected"][ref]
            strings=[]
            for m in ("6666","3666","6366","6636","6663","3333"):
                a=parse(view[m],1)[0]
                strings.append("".join(str(u-15) if 15<=u<=24 else "*" for u in a if u!=198))
            examples.append([tag.capitalize(),bg.capitalize(),*strings])
        for k in PLANS:
            x,y=generated["small"][k],generated["large"][k]
            sx,sy=same(x,GOALS),same(y,GOALS)
            same_ids=same(x,y)
            row=dict(small=count(sx),large=count(sy),both=count(sx&sy),
                     shared=count(same_ids),shared_miss=count(same_ids&~sx))
            data["both"][k]=row
            print(k,list(row.values()))
        for k in PLANS:
            if tag==active[0]:repeat.append([LABELS[k]])
            repeat[list(PLANS).index(k)].extend(data["both"][k].values())
    for tag in active:
        table("chain_"+tag,[r[1:] for r in scores if r[0]==tag.capitalize()])
    table("chain_both",repeat)
    table("chain_example",examples)
    (HERE/"chain_summary.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()

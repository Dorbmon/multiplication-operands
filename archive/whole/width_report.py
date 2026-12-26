"""Compare token and visible-string scoring of four-digit free responses."""
from collections import Counter
import json
import numpy as np
from measure import table,count
from scheme import ROOT,MODELS,load
from role_plan import KEYS,PREFIX,cases,fact,LONG


def score(key):
    o=load(key,'wide')
    assert (o['meta']['name'],o['meta']['revision'])==MODELS[key][:2]
    assert o['meta']['prefix']==PREFIX and o['cases']==cases()
    assert tuple(o['names'])==LONG
    ids=np.asarray(o['ids'])
    assert ids.shape==(99,len(LONG),5)
    assert np.issubdtype(ids.dtype,np.integer) and ((ids>=0)&(ids<100352)).all()
    assert all(np.array_equal(ids[:,j],ids[:,0]) for j in (2,3))
    lookup=o['vocab']
    def decode(seq):return ''.join(lookup[str(t)] for t in seq)
    assert [[decode(h) for h in row] for row in ids]==o['text']
    labels=np.zeros((99,2,3),int)
    numbers=[]
    for i,((n,b,d),row) in enumerate(zip(o['cases'],o['tokens'],strict=True)):
        values=[]
        for j,(x,(a,v)) in enumerate(zip((b,d),row,strict=True)):
            question,y=fact('wide',n,x)
            assert decode(a)==PREFIX+question and decode(v)==str(y)+'\n'
            assert len(v)==3 and v[-1:]==o['meta']['nl'] and len(str(y))==4
            labels[i,j]=v
            values.append(str(y))
        numbers.append(values)
    def correctness(which):
        tok=(ids[:,:,:3]==labels[:,which,None]).all(-1)
        nl=np.array([[s.startswith(row[which]+'\n') for s in t] for row,t in zip(numbers,o['text'])])
        num=np.array([[s.startswith(row[which]) and len(s)>4 and not s[4].isdigit() for s in t]
                      for row,t in zip(numbers,o['text'])])
        assert np.all(tok<=nl) and np.all(nl<=num)
        return dict(tokens=tok,newline=nl,numeral=num)
    base,target=map(correctness,(0,1))
    result=dict(counts={},suffix={},noncanonical=[])
    for rule in base:
        ok=base[rule][:,0]&target[rule][:,1]
        out=result['counts'][rule]=dict(n=count(ok),left=len({a[0] for a,t in zip(o['cases'],ok) if t}),
             base=count(base[rule][:,0]),target=count(target[rule][:,1]),arms={})
        for i,k in enumerate(LONG):
            hit=target[rule][:,i]
            out['arms'][k]=dict(all=count(hit),eligible=count(hit&ok),unchanged=count(base[rule][:,i]&ok))
    for j,k in enumerate(LONG):
        is_hit=(base if j==0 or j in (2,3) else target)
        for i in np.flatnonzero(is_hit['newline'][:,j]&~is_hit['tokens'][:,j]):
            result['noncanonical'].append(dict(row=int(i),arm=k,question=o['cases'][i],text=o['text'][i][j]))
        result['suffix'][k]=dict(Counter(row[j][4] for row,h in zip(o['text'],is_hit['numeral'][:,j]) if h))
    return result


def main():
    results={}
    rows=[]
    for key in KEYS:
        r=results[key]=score(key)
        for label,u in r['counts'].items():
            row=[{'g41':'4.1 Base','g42':'4.2'}[key],label,u['base'],u['target'],u['n']]
            for name in ('before','after','v','pair','held'):
                row+=[u['arms'][name][f] for f in ('eligible','all')]
            rows.append(row)
            print(row)
        print(key,r['suffix']['base'],r['suffix']['target'],len(r['noncanonical']))
    table('wide',rows)
    (ROOT/'width.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':main()

"""Check the frozen predictions in GRANITE.md against the two new runs."""
import hashlib
import json
import numpy as np

from measure import measure,table
from scheme import ROOT,Local,load,answer,selection

NAMES={'g41':'Granite 4.1 Base','g42':'Granite 4.2'}
PLAN='6851411213492fd4d5d406795ae5739c9c8769b0c498d1a8c81865e4a0f16bfe'


def paired(n,positive,negative):
    # Resample the left operand, keeping every occurrence of it together.
    if not len(n):return None
    groups,idx=np.unique(n,return_inverse=True)
    sample=np.random.default_rng(197642).integers(len(groups),size=(10000,len(groups)))
    delta=positive.astype(float)-negative
    totals=np.bincount(idx,weights=delta)
    dist=totals[sample].sum(1)/np.bincount(idx)[sample].sum(1)
    return dict(left=len(groups),n=len(n),gain=int(sum(positive&~negative)),loss=int(sum(negative&~positive)),
                difference=float(delta.mean()),interval=np.quantile(dist,[.025,.975]).tolist())


def test(k):
    result=measure(k)
    dev=Local(load(k,'dev'))
    run=load(k,'free')
    meta=run['meta']
    assert meta['verified_logits']==3*2*100352 and meta['steps']==2
    assert (meta['embedding_multiplier'],meta['residual_multiplier'],meta['logits_scaling'])==(
        (12.,.22,10.) if k=='g41' else (1.,1.,1.))
    residual=[dev.count(f'R{i}') for i in range(dev.levels)]+[dev.count('reference')]
    drops=-np.diff(residual)
    reads=np.array([dev.count(f'v{i}') for i in range(dev.levels)])
    s,v=result['split'],result['site']
    assert s==int(drops.argmax()) and reads[v]==reads.max()
    assert selection(dev,Local(load(k,'heads')))[v]==run['choice']
    def rank(x,winner):
        return dict(winner=winner,score=int(x[winner]),gap=int(x[winner]-np.delete(x,winner).max()),
                    tied=np.flatnonzero(x==x[winner]).tolist())
    read=rank(reads,v)
    read['margins']={str(j):dev.rank(f'v{j}')[1] for j in read['tied']}
    drop=rank(drops,s)
    n,b,d=np.array(run['cases']).T
    goal=answer(meta,n*d)
    raw={key:np.asarray(y) for key,y in run['ids'].items()}
    hits={key:(y==goal).all(1) for key,y in raw.items()}
    ok=hits['target']&(raw['clean']==answer(meta,n*b)).all(1)
    N=int(ok.sum())
    assert N==result['free']['n']
    before,after,values=(hits[key][ok] for key in ('before','after','v'))
    suffix=raw['suffix_post'][ok,0]==goal[ok,0]
    dif=int(before.sum()-after.sum())
    all_false=np.zeros(N,bool)
    tests=dict(sites=bool(s==v and min(drops[s],reads[v])>0) if dev.ok.any() else None,
               decline=(2*dif>=N) if N else None,transfer=(2*int(values.sum())>=N) if N else None,
               suffix=bool(suffix.all()) if N else None)
    out=dict(development=int(dev.ok.sum()),drop=drop,read=read,eligible=N,tests=tests,
             decline=paired(n[ok],before,after),transfer=paired(n[ok],values,all_false),
             suffix=int(suffix.sum()),all_rows=paired(n,hits['before'],hits['after']))
    return out


def main():
    assert hashlib.sha256((ROOT/'GRANITE.md').read_bytes()).hexdigest()==PLAN
    out={k:test(k) for k in NAMES}
    rows=[]
    for key,o in out.items():
        def summary(r):
            if r is None:return ['--','--']
            a,b=r['interval']
            return [f"{r['difference']*100:.1f}",f"[{a*100:.1f}, {b*100:.1f}]"]
        rows.append([NAMES[key],o['development'],*[o[tag][field] for tag in ('drop','read')
                         for field in ('score','gap')],o['eligible'],
                     *summary(o['decline']),*summary(o['transfer']),o['suffix']])
        print(key,o['drop'],o['read'],o['tests'])
    table('holdout',rows)
    (ROOT/'holdout.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()

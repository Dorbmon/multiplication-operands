"""Operator-conditioned tests of the routing and projection of the same value."""
import json
import numpy as np
from input_plan import calculate,panel
from gain_plan import correct
from factor_plan import prefix,MIXED,edits,TASKS,width_cases

def score(load,tag):
    keys=TASKS[:2] if tag=='3' else TASKS
    results={}
    eligible={}
    arrays={}
    rows={}
    for k in keys:
        o=load(f'factor_{tag}_{k}')
        r=load('role_'+k)
        assert o['task']==k and o['mode']==tag and o['table']==r['table']
        assert o['meta']==r['meta'] and o['edits']==json.loads(json.dumps(edits()))
        assert o['pairs']==(r['pairs'] if tag in ('native','mixed')else width_cases(int(tag)))
        assert o['prefix']==(panel(k)['prefix'] if tag=='native'else MIXED)
        ids=o['ids']
        assert set(ids)=={'clean','target','sham','both','mean'}|set(edits())
        assert ids['sham']==ids['clean']
        if tag=='native':
            for name,other in [('clean','clean'),('target','target'),('w7a7','H7'),('w8a8','H8'),('both','H78'),('mean','mean')]:
                assert ids[name]==r['ids'][other],(k,name)
        n,b,d=np.asarray(o['pairs']).T
        a=calculate(panel(k)['op'],n,b)
        t=calculate(panel(k)['op'],n,d)
        assert np.all(a!=t)
        assert all(np.asarray(y).shape==(len(a),5)for y in ids.values())
        eligible[k]=correct(ids['clean'],a)&correct(ids['target'],t)
        arrays[k]={h:correct(v,t) for h,v in ids.items()}
        rows[k]=(o,a,t)
    common=np.logical_and.reduce(list(eligible.values()))
    assert common.sum()
    nq=len(n)
    def stats(keep,ids,hits,o,x,t):
        att=np.array(o['attention'])
        lens=np.array(o['lengths'])
        cos=np.array(o['cos'])
        assert att.shape==(nq,5,2) and lens.shape==(nq,2) and cos.shape==(nq,)
        assert np.all((att>=0)&(att<=1)) and np.isfinite(lens).all() and (lens>0).all() and np.all(np.abs(cos)<1.000001)
        lengths=np.array([len(str(v)) for v in x])
        means=lambda a:a[keep].mean(0).tolist()
        out=dict(n=int(keep.sum()),left=len(np.unique(n[keep])),arms={},att={},norm=means(lens),cos=means(cos))
        out['att']['E']=means(att[:,0])
        out['att']['last']=means(att[np.arange(nq),lengths-1])
        out['att']['first_norm']=means(lens*att[:,0])
        for h,y in hits.items():
            out['arms'][h]=dict(exact=int((keep&y).sum()),base=int((keep&correct(ids[h],x)).sum()),all=int(y.sum()))
        return out
    for key in keys:
        o,x,t=rows[key]
        results[key]={label:stats(m,o['ids'],arrays[key],o,x,t) for label,m in [('eligible',eligible[key]),('common',common)]}
    def diff(v):
        return v['w7a7'].astype(int)-v['w8a8'].astype(int)
    interaction={}
    for k in keys[1:]:
        z=(diff(arrays['mul'])-diff(arrays[k]))[common]
        un,inv=np.unique(n[common],return_inverse=True)
        totals=np.bincount(inv,weights=z)
        counts=np.bincount(inv)
        rng=np.random.default_rng(25186)
        take=rng.integers(len(un),size=(10000,len(un)))
        ci=totals[take].sum(1)/counts[take].sum(1)
        interaction[k]=dict(n=len(z),value=float(z.mean()),positive=int((totals>0).sum()),
                      negative=int((totals<0).sum()),left=len(un),interval=np.quantile(ci,[.025,.975]).tolist())
    return dict(tasks=results,interaction=interaction,common=int(common.sum()))

def save(sets,table):
    rows=[]
    vec=[]
    for name,g in sets.items():
        for key,r in g['tasks'].items():
            q=r['common']
            label={'mul':r'$\times$','add':'$+$','sub':'$-$'}[key]
            code={'native':'Original','mixed':'Mixed','2':'Width 2','3':'Width 3'}[name]
            title=[code,label,q['n']]
            rows.append(title+[q['arms'][h]['exact'] for h in ['both','w7a7','w8a8','w7a8','w8a7','w7n8','w8n7','unit7','unit8','fixed7','fixed8','mean']])
            a=q['att']
            vec.append(title+[f'{x:.3f}'for x in a['E']+a['last']+a['first_norm']+q['norm']+[q['cos']]])
    table('factor',rows)
    table('routing',vec)

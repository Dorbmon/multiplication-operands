"""Reconstruct the scalar choice and every count from archived token predictions."""
from gain_plan import VALUES,choose,correct
import numpy as np

def delta(x,y,n,ok):
    z=x[ok].astype(int)-y[ok].astype(int)
    group,inv=np.unique(n[ok],return_inverse=True)
    sizes=np.bincount(inv)
    sums=np.bincount(inv,weights=z)
    draws=np.random.default_rng(7512).integers(0,len(group),size=(10000,len(group)))
    return dict(gain=int((z==1).sum()),loss=int((z==-1).sum()),average=float(z.mean()),
      macro=float(np.mean(sums/sizes)),limits=np.quantile(sums[draws].sum(1)/sizes[draws].sum(1),[.025,.975]).tolist())

def substitutions(o):
    n,b,d=np.asarray(o['cases']).T
    assert np.all((n*b>=100)&(n*d>=100)&(b!=d))
    y={k:np.array(v)for k,v in o['ids'].items()}
    assert all(v.shape==(len(n),5) for v in y.values())
    ok=correct(y['clean'],n*b)&correct(y['target'],n*d)
    first=15+n*d//100
    second=15+n*d//10%10
    out=dict(n=int(ok.sum()),total=len(n),left=len(set(n[ok])),arms={},paired={})
    hits={}
    for k,v in y.items():
        a=v[:,0]==first
        q=a&(v[:,1]==second)
        z=hits[k]=correct(v,n*d)
        out['arms'][k]=dict(first=int((a&ok).sum()),two=int((q&ok).sum()),
                correct=int((z&ok).sum()),raw=int(z.sum()),base=int((correct(v,n*b)&ok).sum()))
    if 'gain'in y:
        for a,b in [('pair','H7'),('pair','gain'),('gain','cap'),('gain','H7'),
                ('pair','fixed'),('pair','boost'),('pair','mean_solo'),('boost','solo')]:
            out['paired'][a+'-'+b]=delta(hits[a],hits[b],n,ok)
    return out

def native(o):
    n,d=np.asarray(o['cases']).T
    assert list(map(tuple,o['cases']))==[(q,k)for q in range(10,100)if q//10 not in (2,5,8)
                        for k in range(1,10)if(q,k)!=(67,5)]
    ids=o['ids']
    assert ids['solo']==ids['center8'] and ids['solo8']==ids['center7']
    ok=correct(ids['collect'],n*d)
    out=dict(n=int(ok.sum()),total=len(n),arms={},attention={})
    for k,v in ids.items():
        z=correct(v,n*d)
        out['arms'][k]=dict(correct=int(z.sum()),lost=int((ok&~z).sum()),gained=int((~ok&z).sum()),
                    changed=int(np.any(np.array(ids['collect'])!=v,axis=1).sum()))
    for i,v in o['attention'].items():
        t=np.asarray(v)
        assert t.shape==(len(n),2,5) and (t>=0).all()and (t.sum(-1)<1.0001).all()
        long=ok&(n*d>=100)
        out['attention'][i]=dict(average=t.mean(0).tolist(),long=t[long].mean(0).tolist())
    return out

def analyze(load,table):
    o=load('gain')
    assert o['chosen']==choose(o['dev'])
    out=dict(chosen=o['chosen'])
    for label in ['dev','test','new']:
        r=o[label]
        if label!='new':
            ref=load('natural_'+label,'circuit')
            assert ref['pairs']==r['cases']
            assert all(r['ids'][x]==ref['arms'][y] for x,y in [('pair','78'),('H7','7'),('clean','clean'),('target','target')])
        else:
            assert r['cases']==o['test']['cases'] and r['prefix']!=o['test']['prefix']
            ref=load('temporal_new','circuit')
            assert r['cases']==ref['pairs'] and r['prefix']==ref['prefix']
            # The temporal runs use a batch of 240 with a duplicate branch.
            # The scalar experiment uses a separate recipient batch of 320.
            out['prefix_batch_diff']={k:int(np.any(np.array(r['ids'][k])[:,:4]!=np.array(ref['arms'][k])[:,:4],1).sum())for k in ['clean','target']}
        if label=='dev':
            assert r['ids']['gain100']==r['ids']['H7']
            assert set(r['ids'])=={'clean','target','H7','pair'}|{k+str(i)for i in VALUES for k in ['gain','fixed']}
        else:
            assert set(r['ids'])=={'clean','target','pair','H7','gain','fixed','cap','sum','cap_sum','solo',
                                  'solo8','boost','merge','static','mean','wrong','mean_solo','wrong_solo'}
        out[label]=substitutions(r)
    r=out['native']=native(o['native'])
    assert r['total']==539 and out['test']['n']==2204
    names={'pair':'H7 and H8','H7':'H7','sum':'Sum','cap_sum':'Capped sum','gain':'Gain',
        'cap':'Capped gain','fixed':'Constant','mean':'Gain on mean','wrong':'Gain on other',
        'solo':'Centered H7','solo8':'Centered H8','boost':'Centered gain','merge':'Centered sum',
        'static':'Centered constant','mean_solo':'Centered mean','wrong_solo':'Centered other'}
    table('gain',[[name,*[out[label]['arms'][k][field]for label in ['test','new']for field in
                 ['first','correct','raw']]]for k,name in names.items()])
    native_labels={'collect':'Original','center7':'Remove R in H7','center8':'Remove R in H8',
        'centerpair':'Remove R in both','units7':'Remove U in H7','units8':'Remove U in H8',
        'unitspair':'Remove U in both','solo':'H7 only','solo8':'H8 only','boost':'H7 with gain',
        'merge':'H7 with sum','static':'H7 constant','mean_solo':'H7 mean with gain'}
    table('native',[[name,*[r['arms'][k][f]for f in ['correct','lost','gained']]]for k,name in native_labels.items()])
    return out

def path(load,table,chosen):
    rows={}
    for label in ['original','new']:
        ref=load('bounded_'+label)
        o=load('scalar_'+label)
        assert o['prefix']==ref['prefix'] and o['bs']==ref['bs']==240 and o['pairs']==ref['pairs']
        assert o['choice']==chosen
        y=o['ids']
        for k,h in [('clean','clean'),('target','target'),('original','bounded'),('mean','drop_r8')]:
            if h in ref['ids']:assert y[k]==ref['ids'][h]
        n,b,d=np.array(o['pairs']).T
        ok=correct(y['clean'],n*b)&correct(y['target'],n*d)
        hits={k:correct(t,n*d)for k,t in y.items()}
        arms={}
        for k,t in hits.items():
            arms[k]=dict(raw=int(t.sum()),correct=int((ok&t).sum()),original=int((ok&correct(y[k],n*b)).sum()),
                         retained=int((ok&t&hits['original']).sum()))
        rows[label]=dict(arms=arms,n=int(ok.sum()),paired={k:delta(hits[k],hits['original'],n,ok)for k in ['gain','boost','mean']})
    labels={'original':'Two heads','mean':'H7 alone','gain':'H7 with gain','capped':'Capped gain','constant':'Constant',
        'neutral':'H7 centered','boost':'Centered gain'}
    for k,s in [('gain','Gain'),('boost','Centered')]:
        for word,t in [('without20','omit M20'),('only20','M20 only'),('without22','no late read'),('free','unrestricted')]:
            labels[k+'_'+word]=s+', '+t
    assert all(set(r['arms'])==set(labels)|{'clean','target'}for r in rows.values())
    table('scalar',[[label,*[rows[tag]['arms'][k][field]for tag in ['original','new']for field in ['correct','retained','raw']]]
                       for k,label in labels.items()])
    return rows

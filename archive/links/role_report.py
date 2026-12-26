"""Compare M0 across contexts and identify where arithmetic operators diverge."""
import numpy as np
from input_plan import TASKS,calculate,panel
from input_report import first_line
from gain_plan import correct

def offsets(load,table):
    sources=load('offset_mul')
    vec={k:np.asarray(v)for k,v in sources['shifts'].items()}
    assert all(len(v)==896 and np.isfinite(v).all()for v in vec.values())
    assert not vec['zero'].any()and np.array_equal(vec['neutral'],-vec['reverse'])
    for j in range(3):assert np.array_equal(np.sort(vec['neutral']),np.sort(vec['random'+str(j)]))
    out=dict(tasks={},geometry={})
    for k,v in vec.items():
        norm=np.linalg.norm(v)
        out['geometry'][k]=dict(norm=float(norm),cosine={q:float((v@x)/max(norm*np.linalg.norm(x),1e-8)) for q,x in vec.items()})
    names=['null','local']+list(vec)
    for k in TASKS:
        o=load('offset_'+k)
        d=o['design']
        ref=load('input_'+k)
        assert o['shifts']==sources['shifts']and d==panel(k)==ref['design']and o['meta']==ref['meta']
        ids=o['ids']
        assert set(ids)=={q+'_'+h for q in ['small','large']for h in names}
        assert all(np.shape(y)==(539,d['steps'])for y in ids.values())
        goal=[calculate(d['op'],n,b)for n,b in d['rows']]
        native=correct(ref['ids']['native'],goal)
        hits={h:correct(y,goal)for h,y in ids.items()}
        results=out['tasks'][k]=dict(native=int(native.sum()),arms={},both={},differences={})
        for q in ['small','large']:
            assert len(set(map(tuple,ids[q+'_null'])))==1
            for h,old in [('zero','direct'),('local','context')]:
                a,b=ids[q+'_'+h],ref['ids'][q+'_'+old]
                results['differences'][q+'_'+h]=sum(first_line(u)!=first_line(v)for u,v in zip(a,b))
        for h,y in hits.items():
            results['arms'][h]=dict(correct=int(y.sum()),kept=int((native&y).sum()))
        for h in names:results['both'][h]=int((hits['small_'+h]&hits['large_'+h]).sum())
    labels={'local':'Local attention','zero':'Zero','bias':'Value bias','neutral':'Text prompt','no_bias':'Text minus bias',
            'mean':'Mean','tens':'Tens','units':'Units','right':'Right','reverse':'Reversed'}
    rows=[]
    for k,r in out['tasks'].items():
        op=r'\times'if k not in ['add','sub']else panel(k)['op']
        for tag,(n,b) in zip(['small','large'],panel(k)['anchors']):
            a=lambda h:r['arms'][tag+'_'+h]['correct']
            rows.append([f'$%d{op}%d$'%(n,b),r['native'],*[a(h)for h in labels],
              max(a(f'random{j}')for j in range(3))])
    table('offsets',rows)
    return out

def roles(load,table):
    main=load('natural_test','circuit')
    ref=load('specificity','circuit')
    base=load('role_mul')
    collected={}
    for tag in ['mul','add','sub']:
        o=load('role_'+tag)
        assert o['table']==base['table'] and o['task']==tag and o['prefix']==panel(tag)['prefix']
        assert o['pairs']==main['pairs']==ref['pairs']
        n,b,d=np.array(o['pairs']).T
        op=panel(tag)['op']
        ids=o['ids']
        assert ids['clean']==ids['null']
        assert all(np.shape(t)==(2510,5)for t in ids.values())
        assert set(ids)=={'clean','target','null','plain','M0','block','H7','H8','H78','other','pre','late','mean',
             'fixed','wrong'}|{'v'+str(i)for i in range(24)}
        if tag=='mul':
            for j in range(24):
                key='v'+str(j)
                assert ids[key]==ref['arms'][key]
            for k,h in [('H7','7'),('H8','8'),('H78','78'),('mean','mean'),('clean','clean'),('target','target')]:
                assert ids[k]==main['arms'][h]
            first=load('first_original')
            for k,h in [('M0','M0'),('block','stop_both'),('plain','plain')]:assert ids[k]==first['ids'][h]
        x,y=calculate(op,n,b),calculate(op,n,d)
        hits={k:correct(t,y)for k,t in ids.items()}
        original={k:correct(t,x)for k,t in ids.items()}
        ok=original['clean']&hits['target']
        collected[tag]=(ok,hits,original)
    common=np.logical_and.reduce([v[0] for v in collected.values()])
    result=dict(common=int(common.sum()),tasks={})
    for k,(ok,hits,base)in collected.items():
        info=result['tasks'][k]=dict(n=int(ok.sum()),arms={})
        for h,y in hits.items():
            info['arms'][h]=dict(raw=int(y.sum()),correct=int((ok&y).sum()),base=int((ok&base[h]).sum()),
                 common=int((common&y).sum()))
        peak=max(range(24),key=lambda i:info['arms']['v'+str(i)]['correct'])
        info['peak']=peak
    rows=[]
    for tag,label in zip(['mul','add','sub'],[r'$\times$','$+$','$-$']):
        q=result['tasks'][tag]
        i=q['peak']
        rows.append([label,q['n'],i,*[q['arms'][k]['correct']for k in ['M0','plain','block','v16','H7','H8','H78','other','pre','late','mean','wrong']]])
    table('roles',rows)
    return result

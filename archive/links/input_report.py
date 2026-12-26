"""Verify every first-layer arithmetic prediction through the first newline."""
import numpy as np
from input_plan import panel,TASKS,SIZES,channel_sets,calculate
from gain_plan import correct

def first_line(row):
    return tuple(row[:row.index(198)+1]if 198 in row else row)

def measure(load):
    raw=load('input_mul')
    basis=raw['book']
    err=np.asarray(basis['errors'])
    order=np.argsort(-np.array(basis['score']),kind='stable').tolist()
    count=int(np.flatnonzero(err<.1)[0])
    assert order==basis['order'] and count==basis['count']
    assert np.isfinite(err).all()and err.shape==(basis['width']+1,)and err[0]==1 and err[-1]==0
    assert np.shape(basis['mlp'])==(10,896)and np.shape(basis['channels'])==(10,basis['width'])
    outcomes=dict(count=count,width=basis['width'],fit=float(err[count]),sizes={str(z):float(err[z]) for z in SIZES},tasks={})
    for k in TASKS:
        o=load('input_'+k)
        d=panel(k)
        assert o['task']==k and o['design']==d and o['meta']==raw['meta']
        assert o['sets']==(channel_sets(basis['width'],count,order) if k=='mul'else {})
        ids=o['ids']
        names=['null','sham','direct','delta','context','wrong']+list(o['sets'])
        assert set(ids)=={'native'}|{s+'_'+h for s in ['small','large']for h in names}
        assert all(np.shape(y)==(539,d['steps']) for y in ids.values())
        assert all(min(y)>=0 for a in ids.values()for y in a)
        goal=[calculate(d['op'],*row)for row in d['rows']]
        hits={q:correct(y,goal)for q,y in ids.items()}
        ordinary=hits['native']
        line=[first_line(y)for y in ids['native']]
        x=outcomes['tasks'][k]=dict(total=len(goal),native=int(ordinary.sum()),conditions={},both={})
        for q,anchor in zip(['small','large'],d['anchors']):
            a=q+'_null'
            assert ids[a]==ids[q+'_sham']
            assert len(set(map(tuple,ids[a])))==1
            entry=x['conditions'][q]=dict(anchor=anchor,base=bool(correct(ids[a][:1],[calculate(d['op'],*anchor)])[0]),arms={})
            for label in names:
                h=q+'_'+label
                yes=hits[h]
                same=np.array([first_line(r)==l for r,l in zip(ids[h],line)])
                assert np.all(same[yes&ordinary])
                entry['arms'][label]=dict(correct=int(yes.sum()),kept=int((yes&ordinary).sum()),
                    gained=int((yes&~ordinary).sum()),lost=int((~yes&ordinary).sum()),
                    same=int(same.sum()),same_wrong=int((same&~ordinary).sum()))
            if k=='mul':
                entry['all_check']=sum(first_line(r)!=first_line(t)for r,t in zip(ids[q+'_direct'],ids[q+'_all']))
        for label in names:
            yes=hits['small_'+label]&hits['large_'+label]
            x['both'][label]=dict(correct=int(yes.sum()),kept=int((yes&ordinary).sum()))
    return outcomes

def analyze(load,table):
    o=measure(load)
    tasks={'mul':r'$2\times 1$','add':r'$2+1$','sub':r'$2-1$','long':r'$3\times 1$','wide':r'$2\times 2$'}
    rows=[]
    for key,name in tasks.items():
        item=o['tasks'][key]
        for label,z in item['conditions'].items():
            a=z['arms']
            anchor=r'\times'if key not in ['add','sub']else panel(key)['op']
            equation='$'+str(z['anchor'][0])+anchor+str(z['anchor'][1])+'$'
            rows.append([name,equation,item['native'],*[a[k]['correct']for k in ['null','direct','delta','context','wrong']],
               *[a['direct'][f]for f in ['kept','same','same_wrong']],item['both']['direct']['correct']])
    table('input',rows)
    m=o['tasks']['mul']
    cols={'top'+str(z):str(z)for z in SIZES}
    cols.update({'chosen':str(o['count']),'other':'Rest','all':'All'})
    def scores(key):return [m['conditions'][q]['arms'][key]['correct']for q in ['small','large']]+[m['both'][key]['correct']]
    vals=[[v,*scores(k)]for k,v in cols.items()]
    controls=np.array([scores('random'+str(j)) for j in range(5)])
    vals.append(['Random',*[f'{a}--{b}'for a,b in zip(controls.min(0),controls.max(0))]])
    table('input_units',vals)
    return o

"""Recreate both rankings, unit partitions, value changes and exact free effects."""
import numpy as np
from scoring import load
from parts_report import score
from attribution_plan import MIDPOINTS,unpack
from attribution_report import stats
from tap_report import arrays,compare,tally
from unseen_plan import FOLDS,SIZES,train,fold,rows_for,masks
from fixed_plan import grid
from inside_plan import transitions

def measure(key,r,exists,partial):
    d=load(key+'_unseen')
    assert d['meta']==r['meta'] and d['site']==15
    assert set(d['folds'])==set(map(str,FOLDS))and d['width']==r['attribution']['width']
    offsets=d['offsets']
    assert offsets==load(key+'_attribution')['offsets']
    rows=[]
    values=[]
    subsets=[]
    out={'folds':{},'arms':{},'overlap':{}}
    for unit in FOLDS:
        x=d['folds'][str(unit)]
        assert x['train']==train(unit)and x['small']==train(unit,True)and x['rows']==rows_for(unit)
        assert not set(sum(x['train'],[])).intersection(sum(x['rows'],[]))
        ga,gb=[np.array(x['gradients'][k])for k in ('all','few')]
        assert ga.shape==gb.shape==(MIDPOINTS,d['width'])and np.isfinite(ga).all()and np.isfinite(gb).all()
        score9=ga.mean(0)
        spec=masks(score9,gb.mean(0),offsets)
        subsets.append(spec)
        assert list(spec)==x['labels']
        assert x['shape']==[150,len(spec)+2,r['inside']['dev']['width']]
        v=unpack(x['packed'],x['shape'])
        assert np.array_equal(v[:,0],v[:,2])
        err,par=stats(v)
        out['folds'][unit]=dict(integral=float(score9.sum()),few=float(gb.mean(0).sum()),selection={},
                  arms={k:dict(error=float(e),parallel=float(p))for k,e,p in zip(spec,err,par)})
        for n in SIZES:
            k='keep'+str(n)
            j='drop'+str(n)
            z='random'+str(n)
            a=spec[k]
            assert len(a)==len(set(a))==len(spec[z])==len(spec['few'+str(n)])==n
            assert len(set(spec[k])|set(spec[j]))==d['width'] and len(spec[j])==d['width']-n
            counts={}
            for i,(lo,hi)in offsets.items():
                def count(ix):return int(np.sum((ix>=lo)&(ix<hi)))
                counts[i]=count(a)
                assert count(a)==count(spec[z])
            out['folds'][unit]['selection'][n]=dict(counts=counts,influence=float(score9[a].sum()))
        rows.extend(x['rows'])
        values.append(v)
    assert sorted(rows)==sorted(transitions('test'))
    for n in SIZES:
        a,b=(set(z['keep'+str(n)])for z in subsets)
        out['overlap'][n]=len(a&b)
    error,par=stats(np.concatenate(values))
    for k,e,p in zip(spec,error,par):out['arms'][k]=dict(error=float(e),parallel=float(p))
    if not partial or exists('unseen_value'):out['answers']=score(key,r,list(spec),key+'_unseen_value')
    if not partial or exists('unseen_live'):
        y=load(key+'_unseen_live')
        assert y['meta']==r['meta'] and y['plans']==list(spec) and y['site']==15 and y['cases']==grid()
        ids,orig,hit,n=arrays(dict(y,rows=y['cases']))
        assert set(ids)=={'base','target'}|set(spec)
        assert np.array_equal(ids['base'],ids['null'])
        ok=orig['base']&hit['target']
        out['live']=dict(n=tally(ok),arms={},paired={})
        for k in ids:
            out['live']['arms'][k]=dict(hit=tally(ok&hit[k]),base=tally(ok&orig[k]),raw=tally(hit[k]),
                     by_unit={u:[tally(ok&hit[k]&(n%10==u)),tally(ok&(n%10==u))]for u in range(10)})
        for v in SIZES:
            a=hit['keep'+str(v)]
            for k in ['random','few']:
                out['live']['paired'][k+str(v)]=compare(a,hit[k+str(v)],ok,n)
    return out

def save(results,table):
    q=results['q35s'].get('unseen',{})
    if 'answers' not in q or 'live'not in q:return
    rows=[]
    for n in SIZES:
        def report(k):
            label=k+str(n)
            m=q['arms'][label]
            p=q['live']['arms'][label]
            return [f"{m['error']:.3f}",q['answers']['arms'][label]['correct'],p['hit']]
        rows.append([n,q['overlap'][n],*[x for k in ['keep','drop','random','few']for x in report(k)]])
    table('series_unseen',rows)

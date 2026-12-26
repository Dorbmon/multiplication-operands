"""Recompute the gradient ranking, tests of the masks and all value errors."""
import numpy as np
from scoring import load
from parts_report import score
from attribution_plan import sizes,pick,rank,sets,unpack,MIDPOINTS
from inside_plan import transitions,SITES

def stats(t):
    v=t.astype(np.float64)
    contrast=v[:,1]-v[:,0]
    change=v[:,2:]-v[:,:1]
    mass=np.square(contrast).sum()
    err=np.square(v[:,2:]-v[:,1:2]).sum((0,2))/mass
    dot=(change*contrast[:,None]).sum((0,2))/mass
    return err,dot

def measure(key,r,exists,partial):
    d=load(key+'_attribution')
    assert d['meta']==r['meta']and d['site']==SITES[key][0]
    w=d['width']
    a=np.asarray(d['gradient'])
    assert a.shape==(MIDPOINTS,w)and np.isfinite(a).all()
    g=a.mean(0)
    e=np.array(d['energy'])
    assert e.shape==(w,) and (e>=0).all()
    if exists('tap'):
        t=load(key+'_tap')
        assert t['energy'][:w]==d['energy']
    vdim=d['dev']['shape'][-1]
    assert vdim==r['inside']['dev']['width']
    assert d['grid']==sizes(w)
    q=unpack(d['dev_curve'],(60,2+len(d['grid']),vdim))
    curve,projection=stats(q)
    ix=pick(curve)
    assert d['grid'][ix]==d['chosen']
    n=d['chosen']
    masks=sets(g,e,d['offsets'],n)
    assert list(masks)==d['labels'] and {k:v.tolist()for k,v in masks.items()}==d['masks']
    result=dict(chosen=n,width=w,attribution=float(g.sum()),predicted=float(projection[-1]),
         sizes=d['grid'],curve=curve.tolist(),parallels=projection.tolist(),arms={},locations={})
    for k,y in masks.items():
        assert len(set(y))==len(y)and (y<w).all()and (y>=0).all()
        result['arms'][k]=dict(size=len(y),mass=float(e[y].sum()/e.sum()),influence=float(g[y].sum()))
    for i,(lo,hi)in d['offsets'].items():
        b=masks['chosen']
        result['locations'][i]=dict(size=int(np.sum((lo<=b)&(b<hi))),score=float(g[lo:hi].sum()),energy=float(e[lo:hi].sum()/e.sum()))
    for label in ['dev','test']:
        o=d[label]
        assert o['rows']==transitions(label)
        assert o['shape']==[len(o['rows']),len(masks)+2,vdim]
        raw=unpack(o['packed'],o['shape'])
        assert np.array_equal(raw[:,0],raw[:,2])
        loss,z=stats(raw)
        for k,h,p in zip(masks,loss,z):result['arms'][k][label]=dict(error=float(h),parallel=float(p))
    if not partial or exists('attribution_answer'):result['answers']=score(key,r,d['labels'])
    return result

def save(results,table):
    x=results.get('q35s',{}).get('attribution')
    if not x:return
    rows=[]
    names={'null':'No change','all':'Complete','chosen':'Selected','rest':'Complement','abs':'Absolute',
             'pooled':'Pooled','balanced':'Balanced'}
    for i in range(5):names['random'+str(i)]='Random '+str(i+1)
    for k,label in names.items():
        a=x['arms'][k]
        row=[label,a['size'],f"{a['mass']:.3f}",f"{a['influence']:.3f}",f"{a['dev']['error']:.3f}",f"{a['test']['error']:.3f}"]
        if 'answers'in x:
            m=x['answers']['arms'][k]
            row.extend(m[j]for j in ['correct','base','raw'])
        rows.append(row)
    table('series_influence',rows)

"""Summarize MLP edits, separating ordinal evidence from other digit preferences."""
import gzip
import json
import numpy as np
from plan import ROOT,DATA,DEV,grid,DIM
from receiver_plan import rows,target
from mix_plan import FRESH,BLOCKS,SIZES,SEEDS,BASIS,WIDTH,TRAIN,summary,conditions
from depth_report import exact_rows,INDEX,SLOPE,count

def collect(part,depth,alphabet,r,tag):
    assert len(part['parts'])==3
    n,b,d=np.array(rows('test')).T
    base=target(n*b)
    goal=target(n*d)
    clean,correct=(np.vstack([p[name]for p in part['parts']])for name in ['clean','target'])
    ok=(clean==base).all(1)&(correct==goal).all(1)
    pos=np.concatenate([p['position']for p in part['parts']])
    assert pos.shape==n.shape and np.isfinite(pos).all()
    assert len(set(pos))==4
    scores={}
    ids={}
    t=part['parts']
    labels=['full','right']+[str(j)+'_'+k for j in BLOCKS for k in conditions()]
    assert all(set(g['result'])==set(labels)for g in t)
    for k in labels:
        a=np.vstack([p['result'][k]['ids']for p in t])
        z=np.vstack([p['result'][k]['logits']for p in t])
        assert a.shape==base.shape and z.shape==(len(n),10)
        assert np.isfinite(z).all() and a.min()>=0
        valid=(a[:,1]>=15)&(a[:,1]<25)
        assert np.array_equal(a[valid,1],z[valid].argmax(1)+15)
        assert np.array_equal(clean[:,0],a[:,0])
        ids[k],scores[k]=a,z
    if tag!='fresh':
        m=tag+'_test'
        ref=exact_rows(depth['groups'][m],False)['1']
        assert part['prefix']==depth['groups'][m]['prefix']
        assert np.array_equal(clean,r['groups'][m]['ids']['clean'])
        assert np.array_equal(correct,r['groups'][m]['ids']['target'])
        assert np.array_equal(ids['full'],alphabet['groups'][m]['ids']['b2'])
        for u,v in [('right','original'),('full','mask7'),('22_hold','mask6'),('23_hold','mask3')]:
            assert np.array_equal(ids[u],ref[v]['ids'])and np.array_equal(scores[u],ref[v]['logits'])
    else:
        assert part['prefix']==FRESH
        disjoint={(13,6),(25,7),(82,4)}
        assert set(zip(n,b)).isdisjoint(disjoint)and set(zip(n,d)).isdisjoint(disjoint)
    goals=(n*d//10)%10
    starts=(n*b//10)%10
    idx=np.arange(len(n))
    def contrast(x):
        return x[idx,goals]-x[idx,starts]
    def describe(x):
        most=x[idx,goals]-np.where(np.arange(10)==goals[:,None],-np.inf,x).max(1)
        return dict(contrast=float(contrast(x)[ok].mean()),margin=float(most[ok].mean()))
    def gain(m):
        centered=m-m.mean(1)[:,None]
        slope=centered@SLOPE
        order=slope[:,None]*INDEX
        shape=centered-order
        assert np.allclose(np.sum(order*shape,axis=1),0)
        numerator=np.sum(order[ok]**2)
        den=np.sum(centered[ok]**2)
        return dict(shift=float(contrast(m)[ok].mean()),tilt=float(contrast(order)[ok].mean()),
              residual=float(contrast(shape)[ok].mean()),slope=float((slope*np.sign(d-b))[ok].mean()),
              share=float(numerator/den)if den>0 else 0,positive=count(ok&(contrast(m)>0)),
              negative=count(ok&(contrast(m)<0)),support=count(ok&(contrast(shape)>0)))
    hits={k:(y==goal).all(1)for k,y in ids.items()}
    out=dict(n=count(ok),total=len(n),left=len(set(n[ok])),clean=count((clean==base).all(1)),answers={},changes={},
             contribution={},prefix=part['prefix'])
    for k,y in ids.items():
        ref='right' if k in ('full','right')else k[:2]+'_hold'
        out['answers'][k]=dict(exact=count(ok&hits[k]),raw=count(hits[k]),tens=count(ok&(y[:,1]==goal[:,1])),
                  lost=count(ok&hits['full']&~hits[k]),extra=count(ok&~hits['full']&hits[k]),
                  base=count(ok&(y==base).all(1)),gain=count(ok&hits[k]&~hits[ref]),loss=count(ok&~hits[k]&hits[ref]),
                  **describe(scores[k]))
        out['changes'][k]=gain(scores[k]-scores[ref])
    names,which=np.unique(n[ok],return_inverse=True)
    sizes=np.bincount(which)
    weights=np.random.default_rng(67393).multinomial(len(names),np.ones(len(names))/len(names),10000)
    def compare(a,b):
        delta=(hits[a].astype(int)-hits[b].astype(int))[ok]
        z=np.bincount(which,weights=delta)
        return dict(gain=count(delta>0),loss=count(delta<0),positive=count(z>0),negative=count(z<0),
                    interval=np.quantile((weights@z)/(weights@sizes),[.025,.975]).tolist())
    for j in BLOCKS:
        prefix=str(j)+'_'
        hold=prefix+'hold'
        out['contribution'][str(j)]=gain(scores['full']-scores[hold])
        out['contribution'][str(j)]['contrasts']={key:compare(prefix+key,hold)for key in conditions()}
        out['contribution'][str(j)]['contrasts']['full']=compare('full',hold)
        for u,v in [('shape','linear'),('gate','up'),('keep64','other64'),('keep64','omit64')]:
            out['contribution'][str(j)]['contrasts'][u+'-'+v]=compare(prefix+u,prefix+v)
    return out

def evaluate(table):
    mix,depth,alphabet,ref=[json.load(gzip.open(DATA/(k+'.json.gz')))for k in ('mix','depth','alphabet','receiver')]
    assert mix['meta']==depth['meta']==alphabet['meta']==ref['meta']and mix['bs']==100
    assert mix['rows']==list(map(list,rows('test')))and mix['arms']==conditions()
    assert len(TRAIN)==215 and not set(TRAIN).intersection((n,b) for n,b,d in mix['rows'])
    plan=summary(mix['design'])
    for k in plan:
        for field in ('top','other'):
            assert plan[k][field]==mix['plan'][k][field]and max(plan[k][field])<WIDTH
        for name,v in plan[k]['fit'].items():
            assert np.isclose(v,mix['plan'][k]['fit'][name])
    results={k:collect(mix['results'][k],depth,alphabet,ref,k) for k in ('original','new','fresh')}
    labels={'hold':'Hold','up':'Up','gate':'Gate','digit':'Readout','rest':'Remainder','both':'Centered',
            'linear':'Linear','quadratic':'Quadratic','shape':'Shape','order2':'Both orders',
            'other64':'Other 64'}
    for i in (1,2,4):labels['pc'+str(i)]='PC '+str(i)
    for i in SIZES:
        labels['keep'+str(i)]='Keep '+str(i)
        labels['omit'+str(i)]='Omit '+str(i)
    for i,s in enumerate(SEEDS):labels['random'+str(s)]='Random '+str(i)
    assert set(labels)==set(conditions())
    rows_out=[]
    for key,name in dict(right='Right alone',full='Full',**labels).items():
        row=[name]
        for r in results.values():
            for j in ('22','23'):
                u=r['answers'][key if key in ('right','full')else j+'_'+key]
                row+=[u['exact'],u['raw'],u['lost']]
        rows_out.append(row)
    table('mix',rows_out)
    c=[]
    for name,o in zip(['Original','New','Fresh'],results.values()):
        for j in ('22','23'):
            v=o['contribution'][j]
            m=v['contrasts']['full']
            c.append([name,'M'+j,o['n'],m['gain'],m['loss'],v['positive'],v['negative']]+
                     [f"{v[k]:.3f}"for k in ('share','shift','tilt','residual')])
    table('response',c)
    (ROOT/'mix.json').write_text(json.dumps(dict(plan=plan,results=results),indent=2,allow_nan=False)+'\n')
    return results

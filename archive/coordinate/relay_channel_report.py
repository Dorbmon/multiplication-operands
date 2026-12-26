"""Test the scalar at E and both downstream calculations independently."""
import numpy as np
import json, gzip
from plan import DATA,ROOT,DIM
from receiver_plan import rows,target
from mix_plan import WIDTH,SEEDS,decode
from depth_report import count
from relay_plan import LAYERS,MODES,EDGE_MODES,SIZES,selection,choices,rank
from alphabet import centers,compress

def verify(design,n):
    t=design
    x={k:np.asarray(v)for k,v in t['predictions'].items()}
    assert all(v.shape==(n,)and np.isfinite(v).all()for v in x.values())
    norm=np.linalg.norm(x['full']-x['start'])
    error=[float(np.linalg.norm(x['keep'+str(i)]-x['full'])/norm) for i in SIZES]
    assert np.allclose(error,t['error'],rtol=1e-7) and t['width']==selection(error)
    a={k:np.array(v)for k,v in t['integrals'].items()}
    assert np.allclose(a['full'],x['full'],atol=1e-5)
    e=float(np.linalg.norm(a['error'])/np.linalg.norm(a['full']-a['start']))
    assert e<1e-4
    masks=choices(t['norms'],t['width'])
    r=rank(t['norms'])['gradient']
    g=np.asarray(t['norms']['gradient'])
    evidence=[]
    for j,h in enumerate(LAYERS):
        top=r[j]
        frac=np.cumsum(g[j,top]**2)/np.sum(g[j]**2)
        evidence.append(dict(layer=h,top=top[:32].tolist(),first=float(frac[0]),
               four=float(frac[3]),thirtytwo=float(frac[31]),global_size=count(masks['global'][j]),
               overlap=count(masks['change'][j]&masks['keep'+str(t['width'])][j])))
    return dict(width=t['width'],errors=error,integral=e,summary=evidence),masks

def panel(t,mix,short,masks,alphabet,width):
    p=t['parts']
    assert t['prefix']==mix['prefix']==short['prefix'] and len(p)==3
    labels=set(masks)|set(EDGE_MODES)|{'start','bf16','bf16_start'}|{k+str(j)for k in MODES for j in (20,21)}
    assert all(set(q['values'])==labels for q in p)
    n,b,d=np.array(rows('test')).T
    full=target(n*d)
    assert all(q['clean']==u['clean'] and q['right']==u['ids']['right'] for q,u in zip(p,short['groups']))
    C=np.vstack([q['clean']for q in p])
    D=np.vstack([q['target']for q in short['groups']])
    ok=(C==target(n*b)).all(1)&(D==full).all(1)
    levels=np.array(p[0]['choices'])
    assert np.all(np.diff(levels)>0) and np.allclose(levels,compress(alphabet,levels,2))
    assert all(q['choices']==p[0]['choices']for q in p)
    table={k:np.concatenate([np.asarray(q['ids'][k])for q in p],axis=1)for k in ('full','small')}
    assert all(v.shape==(4,len(n),4)and np.all(v>=0)and np.all(v[:,:,0]==C[:,0])for v in table.values())
    u={k:np.concatenate([q['values'][k]for q in p])for k in sorted(labels)}
    assert np.allclose(u['bf16'],np.concatenate([q['bfloat']for q in p]),atol=1e-5)
    assert all(np.isfinite(z).all()and z.shape==n.shape for z in u.values())
    refs={'full':np.vstack([q['result']['full']['ids']for q in mix['parts']]),
          'small':np.vstack([q['ids']['XYZ']for q in short['groups']])}
    assert np.allclose(u['full'],u['keep'+str(WIDTH)],atol=1e-6)
    numerics={}
    for k,i in [('full','bf16'),('start','bf16_start')]:
        numerical=abs(u[k]-u[i])
        assert numerical.max()<4
        numerics[k]=dict(maximum=float(numerical.max()),rms=float(np.mean(numerical**2)**.5))
    expected=compress(alphabet,np.concatenate([q['bfloat']for q in p]),2)
    ix=np.arange(len(n))
    def choose(k):
        ids=np.abs(levels[:,None]-k[None,:]).argmin(0)
        assert np.allclose(levels[ids],k)
        return {name:v[ids,ix]for name,v in table.items()}
    assert np.array_equal(compress(alphabet,u['bf16'],2),expected)
    assert all(np.array_equal(o,refs[k])for k,o in choose(expected).items())
    small=short['groups']
    for key,arm in [('mean','src_mean'),('reverse','src_reverse')]:
        ref=np.vstack([q['ids'][arm]for q in small])
        if key=='reverse':assert np.array_equal(choose(-expected)['small'],ref)
    scale=np.linalg.norm(u['full']-u['start'])
    ideal=compress(alphabet,u['full'],2)
    out=dict(n=count(ok),N=len(n),precision=numerics,arms={},comp={})
    ns,group=np.unique(n[ok],return_inverse=True)
    weights=np.random.default_rng(8787).multinomial(len(ns),np.ones(len(ns))/len(ns),10000)
    sizes=np.bincount(group)
    for name,x in u.items():
        msg=compress(alphabet,x,2)
        answer=choose(msg)
        a=out['arms'][name]=dict(error=float(np.linalg.norm(x-u['full'])/scale),
            message=count(msg==ideal),match=count(msg==expected),eligible_match=count(ok&(msg==expected)))
        for key,y in answer.items():
            hit=(y==full).all(1)
            orig=(refs[key]==full).all(1)
            a[key]=dict(hit=count(ok&hit),raw=count(hit),gained=count(ok&hit&~orig),lost=count(ok&orig&~hit))
    wn=str(width)
    for i,j in [('keep'+wn,'drop'+wn),('full','keep'+wn),('full','omit2021'),('full','restore21_1'),
                ('at21_1','restore21_1'),('gate20','up20'),('up21','gate21'),('full','start')]:
        answers=[choose(compress(alphabet,u[k],2)) for k in (i,j)]
        results=out['comp'][i+'-'+j]={}
        for key in ('full','small'):
            l,r=[(a[key]==full).all(1)for a in answers]
            delta=l[ok].astype(int)-r[ok].astype(int)
            y=np.bincount(group,weights=delta)
            results[key]=dict(gain=count(delta>0),loss=count(delta<0),positive=count(y>0),negative=count(y<0),
                        interval=np.quantile((weights@y)/(weights@sizes),[.025,.975]).tolist())
    return out

def evaluate(table):
    r,mix,short,q=[json.load(gzip.open(DATA/(name+'.json.gz')))for name in ('relay_channels','mix','short','original')]
    assert r['meta']==mix['meta']==short['meta']==q['meta'] and r['bs']==100
    for group in ('dev','test'):assert r[group]==list(map(list,rows(group)))
    a,masks=verify(r['design'],len(r['dev']))
    assert set(r['panels'])=={'original','new','fresh'}
    alpha=centers(decode(q['training'],215,DIM))
    panels={tag:panel(z,mix['results'][tag],short['results'][tag+'_test'],masks,alpha,a['width'])
            for tag,z in r['panels'].items()}
    out=dict(dev=a,panels=panels)
    table('channels',[[r['layer'],*r['top'][:4],*[f"{r[k]:.3f}"for k in ('first','four','thirtytwo')],
                      r['global_size'],r['overlap']]for r in a['summary']])
    arms=[u['arms']for u in panels.values()]
    capacity=[]
    for i,width in enumerate(SIZES):
        n=str(width)
        row=[n,f"{a['errors'][i]:.3f}"]
        for x in arms:
            left=x['keep'+n]
            right=x['drop'+n]
            row+=[f"{left['error']:.3f}",left['message'],left['full']['hit'],left['small']['hit'],right['small']['hit']]
        capacity.append(row)
    table('capacity',capacity)
    labels={'bf16':'Reference','full':'Float32','start':'Original scalar','keep'+str(a['width']):'Selected',
          'drop'+str(a['width']):'Complement','global':'Global','change':'Norm'}
    labels.update({'random'+str(k):'Random '+str(i) for i,k in enumerate(SEEDS)})
    labels.update(only20='Only M20 write',only21='Only M21 write',only2021='Only both writes',
           through20='Through M20',omit2021='Cut 20 to 21',except20='Drop M20 write',
           leading20='Leading 32',omit_leading20='Other than 32')
    for j in (20,21):
        for k,v in [('at','Keep '),('restore','Omit ')]:
            for w in (1,4,16,32,64,256):labels[k+str(j)+'_'+str(w)]='M'+str(j)+' '+v+str(w)
        for name in MODES:
            labels[name+str(j)]='M'+str(j)+' '+dict(direct='direct',skip='indirect',gate='gate',up='up',visible='visible',hidden='hidden')[name]
    for j in LAYERS[:-1]:
        labels['pair'+str(j)]=f'Only {j},{j+1}'
        labels['nopair'+str(j)]=f'Omit {j},{j+1}'
    body=[]
    for k,label in labels.items():
        row=[label]
        for x in arms:
            v=x[k]
            row+=[v['message'],v['full']['hit'],v['small']['hit'],v['small']['raw']]
        body.append(row)
    table('upper',body[:20]+body[56:])
    table('upper_mlp',body[20:56])
    (ROOT/'relay_channels.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    return out

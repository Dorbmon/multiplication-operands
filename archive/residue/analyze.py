"""Independent finite-domain scoring of parity and modulo five experiments."""
from pathlib import Path
import gzip,json
import numpy as np
from partitions import panel,partitions

ROOT=Path(__file__).resolve().parent

def load(name):return json.load(gzip.open(ROOT/'data'/(name+'.json.gz')))

def table(name,rows):
    text=''.join(' & '.join(map(str,r))+r' \\'+'\n' for r in rows)
    (ROOT.parent/'tables'/('mod_'+name+'.tex')).write_text(text)

def count(q):return int(np.count_nonzero(q))

def detached(fold=None):
    if fold is None:
        data=load('folds')
        f=list(data['folds'].values())
        assert len(f)==5
    else:
        data=load('fixed')
        f=[data[fold]]
        assert f[0]['prefix']==('23*4=92\n67*5=335\n' if fold=='standard' else '29*3=87\n51*6=306\n82*9=738\n')
    assert data['partitions']==json.loads(json.dumps(partitions()))
    u,b=np.vstack([q['cases'] for q in f]).T
    truth=u*b%10
    assert len(set(zip(u,b)))==len(u)==(90 if fold is None else 100)
    assert u.min()==0 and u.max()==b.max()==9 and b.min()==(1 if fold is None else 0)
    pred={k:np.hstack([v['predictions'][k] for v in f]) for k in f[0]['predictions']}
    pred['original']=np.hstack([q['original'] for q in f])[None]
    if fold is None:
        z=json.load(gzip.open(ROOT.parent/'circuit/data/unit_table.json.gz'))
        for j,t in enumerate(f):
            assert t['cases']==z['folds'][str(j)]['pairs']
            assert list(np.array(t['original'])+15)==z['folds'][str(j)]['prediction']['main']
    def alternatives(c):
        return dict(mean=float(c[1:].mean()),maximum=int(c[1:].max()),better=count(c[1:]>c[0]),tied=count(c[1:]==c[0]))
    out=dict(n=len(u),arms={},error={})
    for k,x in pred.items():
        y=x[0]
        valid=(y>=0)&(y<=9)
        ok=y==truth
        p=valid&(y%2==truth%2)
        m=valid&(y%5==truth%5)
        assert np.array_equal(p&m,ok)
        a=out['arms'][k]=dict(exact=count(ok),digit=count(valid),parity=count(p),five=count(m),
                nonzero=count(ok&(b!=0)))
        if k in ['mod2_both','mod5_both'] and fold is not None:
            div=2 if k=='mod2_both' else 5
            unique={tuple(key):set() for key in zip(u%div,b%div)}
            for v,i,j in zip(y,u%div,b%div):unique[i,j].add(v)
            assert len(unique)==div*div and all(len(g)==1 for g in unique.values())
            a['distinct']=sum(int((i*j)%div==next(iter(v))%div and 0<=next(iter(v))<=9) for (i,j),v in unique.items())
        if len(x)>1:
            c=(x==truth).sum(1)
            assert len(c)==135
            a['pairings']=alternatives(c[:120])
            a['orientations']=alternatives(c[[0]+list(range(120,135))])
    for role in ['left','right']:
        x=np.mean([v['geometry']['fit'][role] for v in f],axis=0)
        out['error'][role]=dict(arithmetic=float(x[0]),other=float(x[1:120].mean()),flips=float(x[120:].mean()))
    return out

def intact(role):
    o=load(role)
    z=load(role+'_hybrid')
    assert o['cases']==panel(role)
    for k in ['meta','original','target','cases','side','bs']:assert o[k]==z[k]
    assert o['ids']['same']==z['ids']['same']
    assert o['ids']['absolute']==z['ids']['native_PF']
    n,b,m,d=np.array(o['cases']).T
    base,target=n*b,m*d
    assert np.all((base%2!=target%2)&(base%5!=target%5))
    assert np.all(n==m) if role=='right' else np.all((b==d)&(n//10==m//10))
    def correct(k,a):
        return (np.array(o[k])==np.array([[15+int(t) for t in str(x)]+[198] for x in a])).all(1)
    ok=correct('original',base)&correct('target',target)
    first=base%10
    last=target%10
    labels={'B':first,'P':(first+5)%10,'F':(last+5)%10,'PF':last}
    hybrid=((b+5)%10,(d+5)%10) if role=='right' else ((n+5)%10,(m+5)%10)
    factor=n if role=='right' else b
    assert all(np.all((h*factor)%10==labels[k]) for h,k in zip(hybrid,['P','F']))
    result=dict(n=count(ok),total=len(n),recipients=len(set(zip(n[ok],b[ok]))),arms={},triple={})
    ids={**o['ids'],**z['ids']}
    for k,t in ids.items():
        y=np.array(t)-15
        result['arms'][k]={a:count((y==v)&ok) for a,v in labels.items()}
        assert sum(result['arms'][k].values())<=result['n']
        result['arms'][k]['raw']={a:count(y==v) for a,v in labels.items()}
        result['arms'][k]['digit']=count(ok&(0<=y)&(y<=9))
    for condition in ['','norm_','fit_','native_','omit_','reverse_']:
        three=np.logical_and.reduce([np.array(ids[condition+k])-15==labels[k] for k in ['P','F','PF']])
        result['triple'][condition or 'shift']=count(three&ok)
    return result

def mixed():
    o=load('mixed')
    ref=load('fixed')
    assert ref['meta']==o['meta']
    metrics={}
    rows=[]
    for tag,label in [('standard','Fixed'),('alternate','Other')]:
        item=o[tag]
        assert item['cases']==ref[tag]['cases']==[[i,j]for i in range(10)for j in range(10)]
        assert item['prefix']==ref[tag]['prefix']
        p=item['predictions']
        assert p['reference']==p['original']==ref[tag]['original']
        n,b=np.asarray(item['cases']).T
        truth=n*b%10
        arms={}
        for k,h in p.items():
            v=np.asarray(h)
            assert v.shape==(100,)
            d=(v>=0)&(v<10)
            arms[k]=dict(exact=count(v==truth),parity=count(d&(v%2==truth%2)),five=count(d&(v%5==truth%5)),
                  active=count((v==truth)&(truth!=0)),errors=np.flatnonzero(v!=truth).tolist())
        diag={}
        for k,m in item['diagnostics'].items():
            v=np.asarray(m['cosine'])
            assert len(v)==100 and np.isfinite(v).all() and (np.abs(v)<=1.00001).all()
            diag[k]=dict(mean=float(v.mean()),positive=count(v>0),error=m['sq_error'],alignment=m['alignment'])
        for i in [None]+list(range(16,24)):
            suffix=''if i is None else '_'+str(i)
            assert arms['original'+suffix]['exact']==arms['reference']['exact']
            rows.append([label,'All' if i is None else i,*[arms[t+suffix]['exact']for t in
                  ('original','sum','mixed','left','right','gate','input','reverse','remove')],
                  '--'if i is None else f"{diag[str(i)]['mean']:.2f}"])
        metrics[tag]=dict(arms=arms,diag=diag)
    table('mixed',rows)
    return metrics

def main():
    rows=[]
    rand=[]
    results={}
    for name,label in [('folds','Folded'),('standard','Fixed'),('alternate','Other')]:
        r=results[name]=detached(None if name=='folds' else name)
        a=r['arms']
        rows.append([label,r['n'],a['original']['exact'],a['mod2_both']['parity'],a['mod5_both']['five'],
                 *[a[k+'_both']['exact'] for k in ('fit','norm','loo')]])
        for mode in ['fit','loo']:
            x=a[mode+'_both']
            rand.append([label,mode,x['exact'],*[v for ctrl in ['pairings','orientations'] for v in
                          (f"{x[ctrl]['mean']:.1f}",x[ctrl]['maximum'],x[ctrl]['better'],x[ctrl]['tied'])]])
    table('factors',rows)
    table('controls',rand)
    rows=[]
    for role in ['right','left']:
        r=results[role]=intact(role)
        for label,tip in [('Shift',''),('Size','norm_'),('Fit','fit_'),('Omit','omit_'),('Whole','native_')]:
            rows.append([role.capitalize(),label,*[r['arms'][tip+key][key] for key in ['P','F','PF']],r['triple'][tip or 'shift']])
    table('exchange',rows)
    results['mixed']=mixed()
    (ROOT/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    for name in ['factors','controls','exchange']:print((ROOT.parent/'tables'/('mod_'+name+'.tex')).read_text())

if __name__=='__main__':main()

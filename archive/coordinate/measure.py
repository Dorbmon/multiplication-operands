"""Recreate slope fits and exact-answer tests from ordinary keys, values and token IDs."""
import base64,gzip,json
import numpy as np
from plan import ROOT,DATA,DIM,DEV,features,grid,continuations,Fit,CONTROL,PCA,FEATURES

def decode(t):
    x=np.frombuffer(base64.b64decode(t,validate=True),dtype='<f4').reshape(-1,DIM).astype(float)
    assert np.isfinite(x).all()
    return x

def count(t):return int(np.count_nonzero(t))

def ordered(fit,points,y):
    # Diagnostic of numerical order only, with the hundreds class supplied.
    x=features(points)
    p=x['p']
    h=p//100
    r=fit.decoded(y,h,'p')
    i,j=np.where((h[:,None]==h[None]) & (p[:,None]<p[None]))
    high=x['high']
    low=x['low']
    n=x['n']
    b=x['right']
    groups={'all':i>=0,'same n':n[i]==n[j],'same b':b[i]==b[j],'same high':high[i]==high[j],
            'same low':low[i]==low[j],'high down':high[i]>high[j],'low down':low[i]>low[j],
            'n down':n[i]>n[j],'b down':b[i]>b[j]}
    data=dict(support=[],groups={},features={})
    for k,vals in x.items():
        pred=fit.decoded(y,h,k)
        base=fit.intercept[k][h]
        d0=np.sum((base-vals)**2)
        data['features'][k]=dict(r2=float(1-np.sum((pred-vals)**2)/d0),
                                 mae=float(np.abs(pred-vals).mean()),baseline=float(np.abs(base-vals).mean()))
    for k in range(1,9):
        keep=h==k
        data['support'].append([int(fit.size[k]),count(keep),float(np.abs(r-p)[keep].mean())])
    for k,q in groups.items():
        l,u=i[q],j[q]
        sign=r[u]-r[l]
        def test(v):
            d=v[u]-v[l]
            return float(((d>0)+.5*(d==0)).mean()) if len(d) else None
        data['groups'][k]=dict(n=len(l),sources=len(set(l)|set(u)),pos=count(sign>0),zero=count(sign==0),
            correct=test(r),high=test(high),low=test(low),right=test(b),left=test(n))
    return data

def stats(ids,rows):
    n,b,d=np.asarray(rows).T
    def target(y):return np.array([[15+int(i)for i in str(z)]+[198]for z in y])
    base=target(n*b)
    goal=target(n*d)
    assert np.array_equal(base[:,0],goal[:,0])and np.all(base[:,1:3]!=goal[:,1:3])
    same={k:(v==base).all(1)for k,v in ids.items()}
    exact={k:(v==goal).all(1)for k,v in ids.items()}
    eligible=same['clean']&exact['target']
    assert np.array_equal(ids['right'],ids['same'])and np.array_equal(ids['clean'],ids['sham'])
    for k,x in ids.items():
        assert x.shape==base.shape and np.all(x>=0)
        assert k=='target'or np.array_equal(x[:,0],ids['clean'][:,0])
    out=dict(n=count(eligible),total=len(n),inputs=len(set(n[eligible])),scores={},contrasts={},identity={})
    for name in ('natural','graph'):
        out['identity'][name]=count((ids[name]!=ids[name+'_actual']).any(1))
    for k,y in ids.items():
        out['scores'][k]=dict(hit=count(eligible&exact[k]),base=count(eligible&same[k]),
              first_two=count(eligible&(y[:,:2]==goal[:,:2]).all(1)),raw=count(exact[k]),
              common=count(eligible&exact[k]&exact['natural']),
              gains=count(eligible&exact[k]&~exact['right']),losses=count(eligible&~exact[k]&exact['right']))
    inputs,ix=np.unique(n[eligible],return_inverse=True)
    sizes=np.bincount(ix)
    m=np.random.default_rng(10994).multinomial(len(inputs),np.ones(len(inputs))/len(inputs),10000)
    for a in ('natural','graph'):
        for x,z in [(a+'_p','right'),(a+'_p',a+'_high'),(a+'_p',a+'_right'),(a+'_p',a+'_pc1'),
                    (a,a+'_omit_p'),(a+'_p',a+'_omit_p'),(a,a+'_p')]:
            diff=exact[x].astype(int)-exact[z].astype(int)
            v=np.bincount(ix,weights=diff[eligible])
            out['contrasts'][x+'-'+z]=dict(gain=count(eligible&(diff>0)),loss=count(eligible&(diff<0)),
                positive=count(v>0),negative=count(v<0),interval=np.quantile((m@v)/(m@sizes),[.025,.975]).tolist())
    return out,eligible

def measure(tag):
    obj=json.load(gzip.open(DATA/(tag+'.json.gz')))
    assert obj['tag']==tag and obj['meta']['model']=='Qwen/Qwen2.5-0.5B'
    assert obj['prefix']==('23*4=92\n67*5=335\n'if tag=='original'else '87*3=261\n21*4=84\n58*6=348\n')
    assert obj['heads']==[4,6,0]and obj['edges']==json.load(gzip.open(ROOT.parent/'circuit/data/selection.json.gz'))['edges']
    facts=grid()
    rows=continuations('test')
    assert obj['rows']==list(map(list,facts))and obj['pairs']==list(map(list,rows))
    train=np.array([n//10 in DEV for n,b in facts])
    assert train.sum()==215 and (~train).sum()==398
    allowed=decode(obj['training'])
    values=decode(obj['ordinary'])
    if tag=='original':assert np.array_equal(values[train],allowed)
    else:assert obj['training']==json.load(gzip.open(DATA/'original.json.gz'))['training']
    fit=Fit([f for f,k in zip(facts,train)if k],allowed)
    order=ordered(fit,[f for f,k in zip(facts,train)if not k],values[~train])
    groups=obj['groups']
    assert len(groups)==3 and obj['bs']==100
    ids={k:np.vstack([part['ids'][k]for part in groups])for k in groups[0]['ids']}
    actual,graph=[np.vstack([decode(part[t]) for part in groups]) for t in ['actual','graph']]
    h=ids['clean'][:,0]-15
    h=np.where((h>0)&(h<10),h,0)
    changes=fit.changes(rows,h,actual,graph)
    extra={'clean','target','right','same','sham','E_only','V_only','K_only','natural_actual','graph_actual'}
    extra.update({k+'_'+s for k in ('natural_p','graph_p')for s in ('tens','units','alone')})
    assert set(ids)==set(changes)|extra and all(set(z['ids'])==set(ids) for z in groups)
    out,ok=stats(ids,rows)
    out['order']=order
    out['scale']=fit.scale[::64].tolist()
    out['energy']={}
    for q in ('natural','graph'):
        cell=out['energy'][q]={}
        def energy(x):return np.square(x[ok]/fit.scale).sum()
        for name in fit.axes:
            x=changes[q]
            p=changes[q+'_'+name]
            assert np.isclose(energy(p)+energy(x-p),energy(x),atol=1e-7)
            cell[name]=float(energy(p)/energy(x))
    return out

def table(name,rows):
    (ROOT.parent/'tables'/('coord_'+name+'.tex')).write_text(''.join(' & '.join(map(str,r))+r' \\'+'\n'for r in rows))

def tables(results):
    names={'right':'R only','E_only':'E only','K_only':'R + K','V_only':'R + V','natural':'Complete',
         'p':'Product','omit_p':'Drop product','reverse':'Negative','tens':'First two digits','high':'High','carry':'Carry',
         'low':'Low','n':'Left number','right_feature':'Right digit','units':'Left units','pooled':'Common slope',
         'K0':'First key','K1':'Second key','V':'Value','other_V':'Both keys','p_tens':'Tens only','p_units':'Units only',
         'p_alone':'Without R'}
    names.update({'pc'+str(j):'PC '+str(j) for j in PCA})
    names.update({'matched'+str(j):'Matched '+str(j) for j in CONTROL})
    score=[]
    for k,name in names.items():
        line=[name]
        for r in results.values():
            for src in ('natural','graph'):
                item={'natural':src,'right_feature':src+'_right'}.get(k,k if k in ['right','E_only','K_only','V_only']else src+'_'+k)
                a=r['scores'][item]
                line+=[a[w]for w in ('first_two','hit','raw')]
        score.append(line)
    table('main',score)
    order=[]
    labels={'all':'All','same n':'Fixed left','same b':'Fixed right','same high':'Fixed high','same low':'Fixed low',
            'high down':'High falls','low down':'Low falls','n down':'Left falls','b down':'Right falls'}
    a,b=[r['order']['groups']for r in results.values()]
    for key,name in labels.items():
        d=a[key]
        order.append([name,d['n'],d['sources'],*[f'{u:.3f}'if u is not None else '--'for u in
            [d['high'],d['low'],d['left'],d['right'],d['correct'],b[key]['correct']]]])
    table('order',order)
    feature=[]
    for k in FEATURES:
        row=[names[k if k!='right'else 'right_feature']]
        for r in results.values():
            q=r['order']['features'][k]
            a=r['scores']['oracle_'+k]
            row+=[f"{q['baseline']:.2f}",f"{q['mae']:.2f}",f"{q['r2']:.2f}",
                  f"{r['energy']['natural'][k]:.3f}",a['hit'],a['raw']]
        feature.append(row)
    table('feature',feature)

def main():
    import receiver_report
    import alphabet_report
    import depth_report
    import mix_report
    import short_report
    import relay_channel_report
    relay_channel_report.evaluate(table)
    short_report.evaluate(table)
    import history_report
    history_report.evaluate(table)
    import query_report
    query_report.evaluate(table)
    import template_report
    template_report.evaluate(table)
    mix_report.evaluate(table)
    depth_report.evaluate(table)
    alphabet_report.evaluate(table,decode)
    receiver_report.evaluate(table)
    results={tag:measure(tag)for tag in ('original','new')}
    tables(results)
    (ROOT/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()

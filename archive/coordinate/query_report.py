"""Signed decomposition of the change induced by the supplied first digit."""
import json,gzip
import numpy as np
from query_plan import plans,selected
from depth_report import SLOPE,count
from plan import DATA,ROOT
from mix_plan import TRAIN
from receiver_plan import rows,target

def profile(data,ok):
    x={k:np.array(v)for k,v in data.items()}
    assert all(len(v)==len(ok)and np.isfinite(v).all()for v in x.values())
    def report(v):
        levels=v[ok]
        return dict(mean=float(levels.mean()),rms=float(np.sqrt(np.mean(levels**2))),
                    positive=count(levels>0),negative=count(levels<0))
    assert np.allclose(x['delta'],x['higher_z']-x['lower_z'])
    p=x['sources']
    assert p.shape==(len(ok),14,7)
    assert np.allclose(x['up'],x['skip']+p.sum((1,2))+x['precision'],atol=2e-4)
    assert np.allclose(x['delta'],x['up']+x['gate']+x['formula'],atol=2e-4)
    d={k:report(x[k])for k in ('delta','up','gate','skip','precision','formula')}
    d['attention']=report(p.sum((1,2)))
    d['head_error']=report(p.sum((1,2))-x['heads'].sum(1))
    d['by_head']=p[ok].mean(0).tolist()
    d['by_source']=p[ok].sum(1).mean(0).tolist()
    return d

def analyze(panel,history,choice):
    n,b=np.array(rows('native')).T
    num=n*b
    wanted=target(num)
    prefix=(num//100>=2)&(num//100<=7)
    groups=history['groups']
    clean=np.vstack([g['base']['ids']for g in groups])
    ok=prefix&(clean==wanted).all(1)
    x={k:np.asarray(v)for k,v in panel['obs'].items()}
    assert panel['prefix']==history['prefix']
    def check(key):
        y=x[key+'_y']
        a=x[key+'_logits']
        assert y.shape==num.shape and a.shape==(len(y),10)
        kk=(y>=15)&(y<=24)
        assert np.array_equal(y[kk],a[kk].argmax(1)+15)
    for suffix in ('higher','lower','correct'):
        check(suffix)
        for name in ('z','logits'):
            assert np.array_equal(x[suffix+'_'+name],np.concatenate([g[suffix][name]for g in groups]))
        assert np.array_equal(x[suffix+'_y'],np.vstack([g[suffix]['ids']for g in groups])[:,1])
    calc=profile(x,ok)
    results=dict(n=count(ok),parts=calc,arms={})
    options=plans(choice['heads'])
    for name in ['natural',*options]:
        base=''if name=='natural'else name+'_'
        for suffix in ('higher','lower','correct'):check(base+suffix)
        lower,higher=[base+key for key in ('lower','higher')]
        if not base.startswith('mean_'):
            for k in ('z','logits','y'):assert np.array_equal(x['correct_'+k],x[base+'correct_'+k])
        delta=x[higher+'_z']-x[lower+'_z']
        slope=(x[higher+'_logits']-x[lower+'_logits'])@SLOPE
        hi,lo=x[higher+'_y'],x[lower+'_y']
        valid=ok&(hi>=15)&(hi<=24)&(lo>=15)&(lo<=24)
        results['arms'][name]=dict(rises=count(ok&(delta>0)),mean=float(delta[ok].mean()),
             falls=count(ok&(slope<0)),slope=float(slope[ok].mean()),down=count(valid&(hi<lo)),
             up=count(valid&(hi>lo)),same=count(valid&(hi==lo)),other=count(ok&~valid),
             reference=count(ok&(x[base+'correct_y']==wanted[:,1])),
             deviation=float(np.abs(x[base+'correct_z']-x['correct_z'])[ok].mean()))
    return results

def evaluate(table):
    data,history=[json.load(gzip.open(DATA/(k+'.json.gz')))for k in ('query','history')]
    assert data['meta']==history['meta']and data['channel']==history['channel']==3533
    assert data['train']==list(map(list,TRAIN))and data['rows']==history['rows']==list(map(list,rows('native')))
    choice=selected(data['dev'],TRAIN)
    assert choice==data['choice']
    t=np.asarray(TRAIN).prod(1)//100
    dev=profile(data['dev'],(t>=2)&(t<=7))
    results={k:analyze(data['panels'][k],history['panels'][k],choice)for k in ('original','new','fresh')}
    data0=results['original']['parts']
    rows_out=[]
    for h in range(14):
        z=data0['by_head'][h]
        rows_out.append([h,*[f"{v:.2f}"for v in (choice['means'][h],*z,sum(z))]])
    table('q_source',rows_out)
    names={'natural':'Change token','q':'Q','k':'K','v':'V','kv':'K,V','qkv':'Q,K,V',
           'top':'Q selected','other':'Q remaining','read':'Q earlier'}
    names.update({'mean_'+k:'Mean '+v for k,v in list(names.items())if k!='natural'})
    rows_out=[]
    for key,label in names.items():
        line=[label]
        for o in results.values():
            v=o['arms'][key]
            line+=[v['rises'],f"{v['mean']:.2f}",v['falls'],v['down'],v['reference']]
        rows_out.append(line)
    table('q_hundreds',rows_out)
    out=dict(choice=choice,development=dev,results=results)
    (ROOT/'query.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    return out

"""Validate the number of messages and count successes with each alphabet."""
import json,gzip,numpy as np
from plan import DATA,ROOT,DEV,Fit,grid
from receiver_plan import rows,target,READ
from alphabet import BITS,centers,options

def count(x):return int(np.count_nonzero(x))
def evaluate(table,decode):
    a=json.load(gzip.open(DATA/'alphabet.json.gz'))
    r=json.load(gzip.open(DATA/'receiver.json.gz'))
    d=json.load(gzip.open(DATA/'original.json.gz'))
    u=decode(d['training'])
    model=Fit([f for f in grid()if f[0]//10 in DEV],u)
    assert a['meta']==d['meta']==r['meta'] and a['bs']==100 and a['heads']==list(READ)
    coords=centers(u)
    for b,levels in coords.items():
        for f,v in levels.items():assert np.allclose(v,a['levels'][b][f],atol=1e-8)
    results={}
    for tag in ('original','new'):
        for kind in ('test','native'):
            k=tag+'_'+kind
            o=a['groups'][k]
            base=r['groups'][k]
            assert o['prefix']==base['prefix'] and o['rows']==list(map(list,rows(kind)))
            y={m:np.array(x)for m,x in o['ids'].items()}
            for name in ('clean','mean','sham'):
                assert o['ids'][name]==base['ids'][name]
            pairs=kind=='test'
            for name,z in [('unmodified','right'if pairs else 'clean'),('full','absolute'if pairs else 'projected'),
                       ('old','preserve'if pairs else 'projected')]:
                assert o['ids'][name]==base['ids'][z]
            actual=np.array(o['old'])
            assert actual.shape==(len(o['rows']),)and np.isfinite(actual).all()
            if pairs:
                n,b,c=np.array(o['rows']).T
                pred=np.array(o['predicted'])
                assert np.allclose(pred-actual,base['amount'],atol=1e-5)
                ok=(np.array(base['ids']['target'])==target(n*c)).all(1)
            else:
                n,b=np.array(o['rows']).T
                c=b
                assert o['predicted']==[]
                pred=None
                ok=np.ones_like(n,dtype=bool)
            ok&=(y['clean']==target(n*b)).all(1)
            values=options(coords,actual,pred,o['rows'] if pairs else None)
            assert set(y)==set(values)|{'clean','sham','unmodified'}
            # The same signed symbol within a contrast must give identical
            # outputs, even when it came from a different control.
            for m,z in values.items():
                assert y[m].shape==(len(n),4)
                for w,p in values.items():
                    match=z==p
                    if match.any():assert np.array_equal(y[m][match],y[w][match])
            goal=target(n*c)
            hit={m:(x==goal).all(1)for m,x in y.items()}
            p0=n*c-model.intercept['p'][n*c//100]
            sign=values['b1']
            group=results[k]=dict(n=count(ok),N=len(n),correct_sign=count(ok&(sign*p0>0)),ties=count(ok&(p0==0)),scores={})
            for m,v in hit.items():
                group['scores'][m]=dict(hit=count(ok&v),raw=count(v),lost=count(ok&hit['b1']&~v),
                    gain=count(ok&~hit['b1']&v),tens=count(ok&(y[m][:,1]==goal[:,1])))
            if pairs:
                mismatch=ok&(values['sign_change']!=sign)
                group['conflict']=dict(n=count(mismatch),position=count(mismatch&hit['b1']),
                                        change=count(mismatch&hit['sign_change']))
    labels={'unmodified':'No change','old':'Old position','mean':'Mean','positive':'Positive',
           'negative':'Negative','input_base':'Old sign','sign_change':'Change sign','full':'Continuous'}
    for q in BITS:
        labels['b'+str(q)]=str(q)+' bit'+(''if q==1 else 's')
        labels['r'+str(q)]='Reverse '+str(q)
    def collect(k):
        for panel in ('original_test','new_test','original_native','new_native'):
            h=results[panel]['scores'].get(k,{})
            yield from (h.get(v,'--')for v in ['hit','raw','lost','gain'])
    table('bits',[[name,*collect(k)]for k,name in labels.items()])
    (ROOT/'alphabet.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    return results

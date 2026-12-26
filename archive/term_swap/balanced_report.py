"""Cross-score the two learned decompositions on matched training and test sets."""
import base64
from itertools import product
import numpy as np
from protocol import facts,FOLDS,SEED,SITE,RANK,STEPS,aligned

def measure(key,raw,d,answer,stats):
    assert d['meta']==raw['meta'] and d['site']==SITE[key] and raw['bank_hash']==d['sha']
    rows=facts()
    ids={}
    seeds=list(range(SEED,SEED+3))
    valid=np.array(raw['valid'])
    schedule=list(product(FOLDS,seeds,(0,1)))
    assert len(d['results'])==len(schedule)
    for (fold,seed,alt),z in zip(schedule,d['results']):
        assert (fold,seed,alt)==(z['fold'],z['seed'],z['offset'])
        assert [i for i,_,_ in z['trace']]==list(range(0,STEPS,24))+[STEPS-1]
        assert all(np.isfinite(s) for _,s,_ in z['trace'])
        q=np.frombuffer(base64.b64decode(z['basis'],validate=True),dtype='<f4').reshape(raw['width'],2*RANK)
        assert np.allclose(q.T@q,np.eye(2*RANK),atol=1e-5)
        gs=raw['experiments'][str(fold)]['groups']
        assert set(z['ids'])==set(gs)
        groups=ids.setdefault((seed,alt),{})
        for kind,part in gs.items():
            if kind=='train':
                part=[[i,j]for i,j in part if aligned(rows[i],rows[j])]
                assert len(part)==[1524,1634,1770][fold]
            y=np.asarray(z['ids'][kind])
            assert y.shape==(len(part),3)
            groups.setdefault(kind,[]).append((part,y))
    out={}
    for (seed,alt),gs in ids.items():
        o=out.setdefault(str(seed),{})[str(alt)]={}
        for k,tags in [('fit',['train']),('separate',['separate']),('matched',['same_tens','identical']),('exact',['identical'])]:
            pairs=[]
            predictions=[]
            fit=[0,0,0,0]
            for tag in tags:
                for p,x in gs[tag]:
                    pairs+=p
                    predictions.append(x)
                    if k=='fit':
                        ok=valid[np.array(p)].all(1)
                        h=x==answer(p,alt)[:,1:]
                        fit=np.add(fit,[int(ok.sum()),*(ok[:,None]&h).sum(0)])
            if k=='fit':
                o[k]=np.asarray(fit).tolist()
                continue
            value=np.concatenate(predictions)
            ok=valid[np.array(pairs)].all(1)
            rec=stats(pairs,ok,value,alt)
            rec['other']=stats(pairs,ok,value,1-alt)['aligned']
            e=rec['aligned']
            assert e['n']==rec['other']['n']
            for h in ('T','K'):
                assert e[h]+rec['other'][h]<=e['n']
            o[k]=rec
    return out

def summarize(o):
    rows=[]
    for seed,r in o.items():
        for j,k in enumerate(('Ordinary','Shifted')):
            z=r[str(j)]
            row=[seed,k,*z['fit'][:3]]
            for tag in ('separate','matched','exact'):
                t=z[tag]
                a=t['aligned']
                row+=[a['n'],a['T'],a['K'],a['both'],t['other']['both']]
            rows.append(row)
    return rows

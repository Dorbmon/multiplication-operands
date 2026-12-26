"""Rebuild all folds and outcomes. No GPU, weights or tensor framework required."""
import probes
import balanced_report
import base64
import gzip
import hashlib
import json
import sys
import numpy as np
from protocol import ROOT,facts,terms,labels,train_sites,select,fold_ids,SITE,FOLDS,BATCH,STEPS,RANK,SEED,aligned,compete
def load(name):
    with gzip.open(ROOT/'data'/(name+'.json.gz'))as f:return json.load(f)
def table(name,rows):
    text=''.join(' & '.join(map(str,row))+r' \\'+'\n'for row in rows)
    (ROOT.parent/'tables'/('term_'+name+'.tex')).write_text(text)
def count(z):return int(np.sum(z))
def goal(f,a):return np.asarray([[int(c)+15 for c in str(f[i][0]*f[i][1])]+[198] for i in a])
def answer(rows,offset=0):
    f=facts()
    return 15+np.asarray([labels(f[i],f[j],offset)for i,j in rows])%10
def folds():
    gs={str(j):select(j)for j in FOLDS}
    f=facts()
    for j,r in gs.items():
        seen=set(sum(r['train'],[]))
        test={ix for h,q in r.items()if h!='train'for t in q for ix in t}
        key=lambda x:f[x][0]*f[x][1]//10
        assert not set(map(key,seen)).intersection(map(key,test))
        assert all(fold_ids()[k]==int(j)for k in test)
    lengths={k:sum(len(r[k])for r in gs.values())for k in gs['0']}
    assert lengths['identical']==204 and lengths['same_tens']==1484 and lengths['separate']==4246
    return gs
def check(key,gs):
    d=load(key+'_terms')
    f=facts()
    sites=train_sites(key)
    assert d['key']==key and d['facts']==list(map(list,f)) and d['folds']==fold_ids()
    assert (d['steps'],d['batch'],d['rank'],d['seed'])==(STEPS,BATCH,RANK,SEED)
    ok=(np.asarray(d['clean'])==goal(f,range(len(f)))).all(1)
    assert np.array_equal(d['valid'],ok)and np.array_equal(np.asarray(d['prefix'])[ok],np.asarray(d['clean'])[ok,:2])
    assert set(d['experiments'])==set(gs)
    for j,r in d['experiments'].items():
        assert r['groups']==gs[j]
        expected={f'{i}_0'for i in sites}|{f'{i}_1'for i in (r['choice'],SITE[key])}
        assert set(r['results'])==expected
        for k,v in r['results'].items():
            assert k==str(v['site'])+'_'+str(v['offset'])
            Q=np.frombuffer(base64.b64decode(v['basis'],validate=True),dtype='<f4').reshape(d['width'],-1)
            assert Q.shape[1]==2*RANK and np.isfinite(Q).all()
            assert np.allclose(Q.T@Q,np.eye(2*RANK),atol=1e-5)
            assert [t[0]for t in v['trace']]==list(range(0,STEPS,24))+[STEPS-1]
            assert all(np.isfinite(t[1]) for t in v['trace'])
            assert set(v['ids'])==set(gs[j])
            assert set(v['random'])==set(v['entire'])==(set(gs[j])-{'train'}if not v['offset']else set())
            for tag,rows in gs[j].items():
                assert np.shape(v['ids'][tag])==(len(rows),3)
                if tag!='train':
                    if not v['offset']:
                        assert np.shape(v['random'][tag])==(len(rows),3)
                        assert np.shape(v['entire'][tag])==(len(rows),)
                    continue
                good=ok[np.asarray(rows)].all(1)
                labels0=answer(rows,v['offset'])[:,1:]
                hits=(np.asarray(v['ids'][tag])==labels0)&good[:,None]
                assert hits.sum(0).tolist()==v['counts']
        pick=max(sites,key=lambda i:sum(r['results'][f'{i}_0']['counts'][:2]))
        assert r['choice']==pick
    return d

def pairs(rows,mask):
    ix={(a,b):i for i,(a,b)in enumerate(rows)}
    assert len(ix)==len(rows)
    rev=np.asarray([ix[b,a] for a,b in rows])
    assert np.array_equal(mask,mask[rev])
    return rev

def stats(rows,ok,pred,offset=0,exact=None):
    truth=answer(rows,offset)
    x=np.array(pred)
    assert x.shape==truth[:,1:].shape
    hit=x==truth[:,1:]
    if exact is not None:hit&=exact
    rev=pairs(rows,ok)
    t,k,b=hit.T
    okboth=t&k
    all3=okboth&b
    silent=(truth[:,1:3]==truth[:,0:1]).all(1)
    changes=(truth[:,1:3]!=truth[:,0:1]).all(1)
    def summary(q):
        return dict(n=count(q),T=count(q&t),K=count(q&k),joint=count(q&b),both=count(q&okboth),
                silent=count(q&silent),both_silent=count(q&silent&okboth),
                both_changed=count(q&changes&okboth),triple=count(q&all3),reverse_pairs=count(q&all3&all3[rev])//2,
                T_kept=count(q&(x[:,0]==truth[:,0])),K_kept=count(q&(x[:,1]==truth[:,0])))
    f=facts()
    out=summary(ok)
    out['raw']=summary(np.ones_like(ok))
    for k0,rule in [('competing',compete),('aligned',aligned)]:
        out[k0]=summary(ok&np.asarray([rule(f[a],f[b])for a,b in rows]))
    return out

def concatenate(d,group,site,offset=0,field='ids'):
    rows=[]
    v=[]
    for r in d['experiments'].values():
        i=r['choice'] if site=='fit' else site
        for tag in group:
            rows+=r['groups'][tag]
            v+=r['results'][f'{i}_{offset}'][field][tag]
    return rows,np.asarray(v)

def panel(d,key,group):
    out={}
    for i in train_sites(key)+['fit']:
        rows,v=concatenate(d,group,i)
        ok=np.array(d['valid'])[np.asarray(rows)].all(1)
        out[str(i)]=stats(rows,ok,v)
        if i in (SITE[key],'fit'):
            alt=concatenate(d,group,i,1)[1]
            out[str(i)]['alternative']=stats(rows,ok,alt,1)
            out[str(i)]['random']=stats(rows,ok,concatenate(d,group,i,field='random')[1])
            y=concatenate(d,group,i,field='entire')[1]
            target=answer(rows)
            out[str(i)]['entire']=[count(ok&(y==t)) for t in target.T]
            x=(v==target[:,1:])
            b=(alt==answer(rows,1)[:,1:])
            f=facts()
            allowed=ok&np.asarray([aligned(f[l],f[r])for l,r in rows])
            out[str(i)]['contrast']={'gains':(allowed[:,None]&x&~b).sum(0).tolist(),
                                   'losses':(allowed[:,None]&~x&b).sum(0).tolist()}
    return out

def greedy(key,d):
    o=load(key+'_greedy')
    assert o['meta']==d['meta'] and o['site']==SITE[key]
    assert o['arms']==['base','donor','sham','T','K','both','alt_T','alt_K','alt_both','full']
    out={}
    for kind,groups in [('exact',['identical']),('matched',['identical','same_tens'])]:
        rows=[]
        ids=[]
        for j,v in o['folds'].items():
            for tag in groups:
                g=v[tag]
                assert g['rows']==d['experiments'][j]['groups'][tag]
                rows+=g['rows']
                ids+=g['ids']
        y=np.asarray(ids)
        assert y.shape==(len(rows),10,4)and np.array_equal(y[:,0],y[:,2])
        a,b=np.asarray(rows).T
        p,q=goal(facts(),a),goal(facts(),b)
        assert np.array_equal(p[:,0],q[:,0])and np.array_equal(p[:,1],q[:,1])
        assert np.array_equal(y[:,2:,0],np.broadcast_to(y[:,:1,0],y[:,2:,0].shape))
        ok=(p==y[:,0]).all(1)&(q==y[:,1]).all(1)
        exact=(y[:,:,[0,2,3]]==p[:,None,[0,2,3]]).all(-1)
        z=out[kind]={}
        for off,tag in enumerate(('primary','alternative')):
            sl=slice(3+3*off,6+3*off)
            pred=y[:,sl,1]
            # A predicted alternative can require another hundreds digit.
            # If so it cannot succeed in the unchanged-prefix whole-answer test.
            f=facts()
            required=np.array([labels(f[i],f[j],off)for i,j in rows])[:,1:]//10+15
            compatible=required==p[:,0:1]
            if not off:assert compatible.all()
            t=z[tag]=stats(rows,ok,pred,off,exact[:,sl]&compatible)
            t['same_hundreds']=count(ok&compatible.all(1))
            t['keep_hundreds_only']=stats(rows,ok,pred,off,exact[:,sl])
            t['tens']=stats(rows,ok,pred,off)
            _,previous=concatenate(d,groups,SITE[key],off)
            both=ok&np.asarray(d['valid'])[np.array(rows)].all(1)
            t['same_tens']=(both[:,None]&(previous==pred)).sum(0).tolist()
            t['common']=count(both)
        z['entire_original']=count(ok&(y[:,-1]==p).all(1))
    return out

def representation(key,d):
    z=load(key+'_tens')
    sha=hashlib.sha256()
    features={}
    for i,text in z['bank'].items():
        raw=np.frombuffer(base64.b64decode(text,validate=True),dtype='<u2')
        a=(raw.astype(np.uint32)<<16).view(np.float32).reshape(len(facts()),d['width'])
        assert np.isfinite(a).all()
        sha.update(a.tobytes())
        features[i]=a.astype(np.float64)
    assert z['bank_hash']==d['bank_hash']==sha.hexdigest()
    return features

def decode(key,d):
    x=representation(key,d)
    n,b=np.asarray(facts()).T
    answer=n*b//10
    y=n%10*b//10
    digit=np.eye(10)
    x['digits']=np.hstack([digit[n//10],digit[n%10],digit[b]])
    x['prefix']=np.hstack([digit[answer//10],digit[answer%10]])
    fold=np.asarray(d['folds'])
    ok=np.asarray(d['valid'])
    out={}
    for k,a in x.items():
        pred=np.zeros(len(n))
        for j in FOLDS:
            train=ok&(fold!=j)
            test=fold==j
            z=a[train].copy()
            h=y[train].astype(np.float64)
            for u in np.unique(answer[train]):
                mask=answer[train]==u
                z[mask]-=z[mask].mean(0)
                h[mask]-=h[mask].mean()
            if k=='prefix':
                assert not np.any(z)
                continue
            kernel=z@z.T
            penalty=.01*np.trace(kernel)/len(kernel)
            alpha=np.linalg.solve(kernel+penalty*np.eye(len(z)),h)
            pred[test]=a[test]@(z.T@alpha)
        assert np.isfinite(pred).all()
        result=out[k]={}
        for tag,names in [('exact',['identical']),('matched',['identical','same_tens'])]:
            rows,_=concatenate(d,names,SITE[key])
            u,v=np.asarray(rows).T
            valid=ok[u]&ok[v]
            assert np.all(y[u]!=y[v])
            hit=(y[u]-y[v])*(pred[u]-pred[v])
            result[tag]=dict(n=count(valid),positive=count(valid&(hit>0)),ties=count(valid&(hit==0)),
                         rate=float(((hit>0)+.5*(hit==0))[valid].mean()))
    return out
def measure(key):
    gs=folds()
    o=check(key,gs)
    output=dict(choices=[g['choice']for g in o['experiments'].values()],primary=SITE[key],clean=sum(o['valid']),
             exact=panel(o,key,['identical']),matched=panel(o,key,['identical','same_tens']),
             separate=panel(o,key,['separate']),decode=decode(key,o))
    output["probes"]=probes.score(o,representation(key,o),concatenate)
    if (ROOT/'data'/f'{key}_balanced.json.gz').exists():output['balanced']=balanced_report.measure(key,o,load(key+'_balanced'),answer,stats)
    if (ROOT/'data'/f'{key}_greedy.json.gz').exists():output['greedy']=greedy(key,o)
    return output
def tables(all0):
    names={'q25':'2.5 / 0.5B','q35s':'3.5 / 0.8B'}
    main=[]
    secondary=[]
    free=[]
    for key,o in all0.items():
        i=str(o['primary'])
        for j,row in o['exact'].items():
            a=o['separate'][j]
            b=o['matched'][j]
            d='--' if j=='fit' else f"{o['decode'][j]['exact']['rate']:.3f}"
            main.append([names[key],j,*[v[m]for v in (a,b,row)for m in ('T','K','both','triple')],d])
        for tag in ['separate','matched','exact']:
            a=o[tag][i]
            for label,q in [('Ordinary',a),('Shifted',a['alternative'])]:
                secondary.append([names[key],tag.capitalize(),label,*[v[t] for v in [q,q['competing'],q['aligned']]for t in ['n','T','K','both']]])
        if 'greedy' in o:
            for tag in ['matched','exact']:
                x=o['greedy'][tag]
                for label,t in [('Ordinary','primary'),('Shifted','alternative')]:
                    q=x[t]
                    free.append([names[key],tag.capitalize(),label,q['n'],q['tens']['T'],q['tens']['K'],q['T'],q['K'],q['joint'],q['both'],q['triple'],q['reverse_pairs']])
    probes.tabulate(all0,names,table)
    table('depth',main)
    table('control',secondary)
    table('free',free)
    for key,o in all0.items():
        if 'balanced'in o:table('balanced_'+key,balanced_report.summarize(o['balanced']))
def main(keys):
    out={k:measure(k)for k in keys}
    tables(out)
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1:]or ['q25','q35s'])

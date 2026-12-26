"""Rebuild the continuation analyses including prefix invariance and sham checks."""
import json
import numpy as np
from panel import continuations
from scoring import load
from cache_plan import Outcomes,scan,heads,test,choose,generation

def measure(key,r,partial,exists):
    first=r['selection']['edge']
    result={}
    for phase in ['dev','heads','test','free']:
        if partial and not exists('cache_'+phase):break
        obj=load(f'{key}_cache_{phase}')
        q=Outcomes(obj)
        assert obj['meta']==r['meta'] and obj['read']==first
        assert obj['pairs']==[list(t) for t in continuations('dev' if phase in ('dev','heads') else 'test')]
        assert all(a.shape==(len(q.n),4) for a in q.ids.values())
        for k,y in q.ids.items():
            if k!='target':assert np.array_equal(y[:,0],q.ids['clean'][:,0])
            if k.startswith('sham') or k=='identity':
                assert np.array_equal(y,q.ids['clean' if phase=='free' else 'reference'])
        if phase=='dev':
            d=q
            expected=scan(q.L,first)
            result['selection']=d.select()
        elif phase=='heads':
            h=q
            expected=heads(d)
            result['order']=choose(d,h)
            for arm in ['v','ev']:
                idx=d.select()[arm+'_full']
                assert np.array_equal(h.ids[arm],d.ids[f'{arm}{idx}'])
        elif phase=='test':
            candidate=q
            expected=test(d,h,first)
        else:
            assert obj['plans']==generation(d,h,first)
            assert set(q.ids)==set(obj['plans'])|{'clean','target'}
            common=set(q.ids)&set(candidate.ids)
            result['match']={k:int((q.hit[k]==candidate.hit[k]).sum()) for k in sorted(common)}
            result['loss_gain']={}
            for k,z in [('both','R'),('both','E'),('values','v_all'),('values','ev_all'),('pairs','v_pair')]:
                a=q.ok&q.hit[k]
                b=q.ok&q.hit[z]
                result['loss_gain'][k+'-'+z]=dict(gain=int((a&~b).sum()),loss=int((b&~a).sum()))
        if phase!='free':
            assert obj['plans']==json.loads(json.dumps({k:[vars(e) for e in v] for k,v in expected.items()}))
            assert set(q.ids)==set(obj['plans'])|{'reference','clean','target'}
            assert set(obj['digit_logits'])==set(obj['ids'])
            assert all(np.isfinite(y).all() for y in q.margin.values())
        result[phase]=q.summary()
    return result

def save(data,table,labels):
    main=[]
    val=[]
    extras=[]
    development=[]
    rows=[]
    aligned=[]
    matched_splits(data)
    for k,r in data.items():
        t=r.get('cache',{})
        if 'free' not in t:continue
        s=t['selection']
        f=t['free']
        d=t['dev']
        n=f['n']
        def counts(arms):return [f['count'][h] for h in arms.split()]
        main.append([labels[k],n,s['R'],s['E'],*counts('R_all E_all RE_all R E both R_minus E_minus split')])
        def heads(role):return ','.join(map(str,t['order'][role][:3]))
        val.append([labels[k],n,s['v_full'],heads('v'),s['ev_full'],heads('ev'),
                        *counts('v_all ev_all values v_pair ev_pair pairs triples')])
        i,j=t['split'],t['shared']
        x=i['exact']
        rows.append([labels[k],i['n'],x['early'],x['late'],x['split'],x['only'],x['loss'],
                     i['tens']['only'],i['pairs'],x['split_both'],x['only_both'],
                     j['n'],j['exact']['split'],j['exact']['only']])
        aligned.append([labels[k],i['n'],x['split'],*[i['aligned'][h] for h in ['n','old','new','other','lost_newline']],
                        *[j['aligned'][h] for h in ['n','old','new','other']]])
        matched=t['match']
        extras.append([labels[k],n,*counts('R_early E_late RE_late R_one E_one'),
               *[f['raw'][h] for h in ['R_all','E_all','both','values']],300*len(matched)-sum(matched.values())])
        development.append([labels[k],d['n'],*[d['count'][h+str(s[h])] for h in ['R','E','v','ev']],
                    *[d['count'][h+'_all'] for h in ['R','E','RE']]])
    for name,z in [('main',main),('value',val),('aux',extras),('dev',development),('split',rows),('aligned',aligned)]:
        table('cache_'+name,z)

def split_counts(key,mask=None):
    """Score the same directed tests singly and in reciprocal pairs."""
    obj=load(key+'_cache_free')
    rows=[tuple(x) for x in obj['pairs']]
    assert rows==continuations('test')
    q=Outcomes(obj)
    mask=q.ok if mask is None else mask
    assert np.all(~mask|q.ok)
    reverse=np.array([rows.index((n,d,b)) for n,b,d in rows])
    first=np.arange(len(rows))<reverse
    assert np.all(first!=first[reverse]) and np.all(reverse[reverse]==np.arange(len(rows)))
    pair=mask&first&mask[reverse]
    out=dict(n=int(mask.sum()),pairs=int(pair.sum()))
    a,b,c='R_early','E_late','split'
    s=obj['read']
    assert obj['plans'][c]==dict(R=list(range(s+1)),E=list(range(s+1,q.L)))
    for arm,pos in [(a,'R'),(b,'E')]:
        assert obj['plans'][arm]=={pos:obj['plans'][c][pos]}
    for label,hits in [('exact',q.hit),('tens',{k:x[:,1]==q.goal[:,1] for k,x in q.ids.items()})]:
        out[label]={}
        both=hits[c]
        need=both&~(hits[a]|hits[b])
        for k,keep in [('early',hits[a]),('late',hits[b]),('split',both),('only',need),
                       ('loss',(hits[a]|hits[b])&~both)]:
            out[label][k]=int((mask&keep).sum())
            out[label][k+'_both']=int((pair&keep&keep[reverse]).sum())
    # Exactly the same two generated tokens precede the units prediction.
    late=q.ids[b]
    aligned=mask&q.hit[c]&(late[:,:2]==q.ids[c][:,:2]).all(1)
    old=aligned&(late[:,2]==q.base[:,2])
    new=aligned&(late[:,2]==q.goal[:,2])
    assert not np.any(old&new)
    assert np.array_equal(aligned&q.hit[b],new&(late[:,3]==q.goal[:,3]))
    out['aligned']=dict(n=int(aligned.sum()),old=int(old.sum()),new=int(new.sum()),
                        other=int((aligned&~(old|new)).sum()),
                        success=int((aligned&q.hit[b]).sum()),
                        lost_newline=int((new&~q.hit[b]).sum()))
    return out

def matched_splits(data):
    keep=np.logical_and.reduce([Outcomes(load(k+'_cache_free')).ok for k in data])
    for k,r in data.items():
        t=r['cache']
        t['split']=split_counts(k)
        t['shared']=split_counts(k,keep)
        assert t['split']['n']==t['free']['n']
        assert t['split']['exact']['split']==t['free']['count']['split']

"""Validate and compare all paths to a units prediction given the same prefix."""
import json
import sys
from pathlib import Path
import numpy as np

from units_plan import KEYS, ROWS, ARMS, ADD, BACK, TO_LATE, TO_SPLIT, select, groups
from checkpoints import MODELS
from scoring import DATA, load
from cache_plan import Outcomes

ROOT=Path(__file__).resolve().parent
LABELS=dict(zip(KEYS,['2.5 / 0.5B','3.5 / 0.8B','3.5 / 4B','3.5 / 9B','G4 / 12B','4 / 35B'],strict=True))


def validate(key):
    obj=load(key+'_units')
    site,heads,count,meta=select(key)
    assert obj['meta']==meta and (meta['name'],meta['revision'])==MODELS[key]
    assert (obj['site'],obj['heads'],obj['groups'])==(site,heads,groups(heads,count))
    assert obj['arms']==ARMS and obj['rows']==list(map(list,ROWS)) and obj['key']==key
    assert len(obj['parts'])==(len(ROWS)+obj['bs']-1)//obj['bs']
    for i,p in enumerate(obj['parts']):
        assert len(p['ids'][0])==len(ROWS[i*obj['bs']:(i+1)*obj['bs']])
    ids,scores=[np.concatenate([p[k] for p in obj['parts']],axis=1) for k in ['ids','scores']]
    assert ids.shape==(len(ARMS),300,4) and scores.shape==ids.shape+(11,) and np.isfinite(scores).all()
    saved=np.array(meta['digits']+meta['nl'])
    assert len(np.unique(saved))==11
    known=np.isin(ids,saved)
    # Full-vocabulary argmax breaks ties by token ID. In Gemma 4 the
    # newline precedes every digit and the digits are not sorted by ID.
    order=np.argsort(saved)
    winner=saved[order][scores[...,order].argmax(-1)]
    assert np.array_equal(ids[known],winner[known])
    ids=dict(zip(ARMS,ids,strict=True))
    scores=dict(zip(ARMS,scores,strict=True))
    for d in (ids,scores):
        for a,b in [('copy_split','split'),('sham','late'),('copy_late','late'),('sham_direct','direct')]:
            assert np.array_equal(d[a],d[b])
        assert np.array_equal(d['clean'][:,:2],d['reference'][:,:2])
        for a in ARMS:
            if a!='target':
                assert np.array_equal(d[a][:,0],d['reference'][:,0])
            if a in TO_LATE+TO_SPLIT:
                b='late' if a in TO_LATE else 'split'
                assert np.array_equal(d[a][:,:2],d[b][:,:2])
    return Outcomes(dict(ids=ids,meta=meta,pairs=ROWS)),scores


def count(m):
    return int(m.sum())


def prefix(q):
    return q.ok&q.hit['split']&(q.ids['late'][:,:2]==q.goal[:,:2]).all(1)


def measure(key):
    q,scores=validate(key)
    clean=load(key+'_cache_free')
    old=Outcomes(dict(clean,ids=dict(clean['ids'],early=clean['ids']['R_early'],late=clean['ids']['E_late'])))
    ix=prefix(q)
    prior=prefix(old)
    gap={k:count(q.hit[k]!=old.hit[k]) for k in ('split','early','late','target')}
    gap['eligible']=count(q.ok!=old.ok)
    gap['aligned']=count(ix!=prior)
    gap['lost']=count(~ix&prior)
    gap['gained']=count(ix&~prior)
    assert gap['lost']+gap['gained']==gap['aligned']
    n,b,d=np.array(ROWS).T
    early=q.ids['late'][:,2]==q.base[:,2]
    still=ix&early
    masks=dict(all=np.ones(len(ROWS),bool),eligible=q.ok,aligned=ix,old=still)
    result=dict(anchor_differences=gap,previous=count(prior),groups={})
    for name,mask in masks.items():
        t=result['groups'][name]=dict(n=count(mask),left=len(set(n[mask].tolist())),arms={})
        hits={}
        for k,y in q.ids.items():
            cur=y[:,2]==q.base[:,2]
            new=y[:,2]==q.goal[:,2]
            assert not np.any(cur&new)
            hits[k]=mask&new
            if name in ('aligned','old') and k not in ('early','clean','reference'):
                assert np.array_equal(y[mask,:2],q.goal[mask,:2]),k
            a=scores[k][:,2,:10]
            g=a[np.arange(len(n)),n*d%10]-a[np.arange(len(n)),n*b%10]
            t['arms'][k]=dict(new=count(new&mask),old=count(cur&mask),
               other=count(~(cur|new)&mask),exact=count(mask&q.hit[k]),
               margin=float(g[mask].mean()) if mask.any() else None)
        both=hits['direct']&hits['relay']
        t['overlap']=dict(both=count(both),direct=count(hits['direct']&~both),relay=count(hits['relay']&~both),
                          neither=count(mask&~(hits['direct']|hits['relay'])))
        assert sum(t['overlap'].values())==count(mask)
    assert result['groups']['old']['arms']['late']['new']==0
    return result


def render(results):
    def save(name,rows):
        (ROOT.parent/'tables'/('units_'+name+'.tex')).write_text(''.join(
            ' & '.join(map(str,x))+' '+chr(92)*2+'\n' for x in rows))
    main=[]
    info=[]
    sub=[]
    reads=[]
    for k,t in results.items():
        model=LABELS[k]
        z=t['anchor_differences']
        def score(p,arms):
            return [p['arms'][a]['new'] for a in arms]
        all_,eligible,aligned,old=(t['groups'][x] for x in ('all','eligible','aligned','old'))
        info.append([model,eligible['n'],t['previous'],aligned['n'],z['lost'],z['gained'],
                     *[z[h] for h in ('eligible','early','late','split')],
                     *score(all_,('late','relay','direct','split'))])
        for tag,p in [('Matched',aligned),('Old',old)]:
            main.append([model,tag,p['n'],p['left'],*score(p,('late','relay','direct','split')),
                         *p['overlap'].values(),*score(p,('only','omit'))])
        for tag,p in [('All',all_),('Matched',aligned),('Old',old)]:
            sub.append([model,tag,p['n'],*score(p,ADD),*score(p,BACK)])
        for a,tag in [('late','Late'),('relay','Relay'),('direct','Direct'),('split','Split'),
                      ('only','One'),('omit','Omit'),('add_pair','Pair'),('back_pair','Restore pair')]:
            v=aligned['arms'][a]
            reads.append([model,tag,v['new'],v['old'],v['other'],v['exact'],
                          '--' if v['margin'] is None else f"{v['margin']:.2f}"])
    save('routes',main)
    save('layout',info)
    save('values',sub)
    save('answers',reads)


if __name__=='__main__':
    results={}
    for k in KEYS:
        if '--partial' in sys.argv and not (DATA/(k+'_units.json.gz')).exists():
            continue
        t=results[k]=measure(k)
        print(k,t['anchor_differences'])
        for name in ('aligned','old'):
            x=t['groups'][name]
            print(name,x['n'],x['overlap'],[x['arms'][a]['new'] for a in
                  ('late','relay','direct','split','only','omit',*ADD,*BACK)])
    if results:
        render(results)
        (ROOT/'units.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')

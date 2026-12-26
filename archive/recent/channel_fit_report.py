"""Separate fit to supplied histories from paired free generation with frozen masks."""
import itertools
import json
import sys

import numpy as np

from checkpoints import MODELS,PREFIX
from scoring import DATA,load
from channel_fit_plan import (training,specs,key_for,SEEDS,STEPS,LR,decode,grid,recipes,
                              SITES,PROMPTS,targets,unpack)
from channel_report import NAMES,counts


def table(name,rows):
    (DATA.parents[1]/'tables'/('channel_fit_'+name+'.tex')).write_text(
        ''.join(' & '.join(map(str,l))+r' \\'+'\n' for l in rows))


def check_meta(obj,key,tag):
    meta=obj['meta']
    assert obj['key']==key and obj['site']==SITES[key]
    assert (meta['name'],meta['revision'])==MODELS[key]
    assert meta['prefix']==PROMPTS[tag] and meta['digits']==list(range(15,25))
    assert meta['nl']==[198] and not meta['bos'] and not meta['tf32']
    assert meta['attention']=='math' and meta['dtype']=='float32'


def train_counts(key):
    o=load(key+'_channel_fit')
    assert o['pairs']==training() and (o['rate'],o['steps'])==(LR,STEPS)
    check_meta(o,key,'original')
    shape=tuple(o['shape'])
    assert shape[0]==24-SITES[key] and shape[1]==3 and shape[2]>1
    assert o['prototypes']==load(key+'_channel_routes_original')['cal']['prototypes']['sha256']
    assert len(o['checks'])==2
    for c in o['checks']:
        rel=abs(c['estimate']-c['predicted'])/abs(c['predicted'])
        assert abs(rel-c['relative'])<1e-8 and rel<.03 and 0<=c['error']<.01 and c['changes']>=0
    plans=decode(o['fits'],shape)
    fits={}
    agreement={}
    for a,s,t in specs():
        k=key_for(a,s,t)
        d=o['fits'][k]
        m=unpack(d)
        loss=np.asarray(d['loss'])
        assert loss.shape==(STEPS,) and (loss>=0).all() and np.isfinite(loss).all()
        y=np.array([targets(*r)[2+2*a:4+2*a] for r in training()])
        dig=np.asarray(d['digits'])
        assert np.issubdtype(dig.dtype,np.integer) and 0<=dig.min()<=dig.max()<10
        assert dig.shape==(len(y)*2,3)
        good=dig.reshape(len(y),2,3)==np.stack([y//100,y//10%10,y%10],2)
        fits[k]=dict(acc=[counts(good[:,:,j]) for j in range(3)],both=counts(good.all((1,2))),
                     split=m.mean((0,2),dtype=np.float64).tolist(),loss0=float(loss[:16].mean()),
                     loss1=float(loss[-16:].mean()))
    for a in range(2):
        for j,h in itertools.combinations(SEEDS,2):
            one,two=[plans[key_for(a,s,'binary')+'_high'][0] for s in (j,h)]
            same=(one==two).mean((0,2))
            p,q=[v.mean(2) for v in (one,two)]
            expected=(p*q+(1-p)*(1-q)).mean(0)
            agreement[f'{a}_{j}_{h}']=[same.tolist(),expected.tolist()]
    return o,dict(checks=o['checks'],fits=fits,agreement=agreement),list(plans)


def contrast(left,condition,a,b,rng):
    # Every draw includes all directed trials for a selected left operand.
    _,idx=np.unique(left[condition],return_inverse=True)
    idx=idx.flatten()
    wins,loss=counts(condition&a&~b),counts(condition&~a&b)
    delta=np.bincount(idx,weights=(a.astype(float)-b)[condition])
    n=np.bincount(idx)
    picks=rng.integers(len(n),size=(10000,len(n)))
    rate=delta[picks].sum(1)/n[picks].sum(1)
    return dict(wins=wins,loss=loss,difference=100*(wins-loss)/int(n.sum()),
                ci=(100*np.quantile(rate,[.025,.975])).tolist())


def test_counts(key,tag,fit,names):
    obj=load(key+'_channel_test_'+tag)
    check_meta(obj,key,tag)
    rows=grid()
    assert obj['tag']==tag and obj['cases']==rows and obj['names']==names
    assert obj['prototypes']==fit['prototypes'] and obj['recipes']==recipes()
    assert obj['masks']=={k:z['sha256'] for k,z in fit['fits'].items()}
    earlier=load(key+'_channel_routes_'+tag)
    assert earlier['cases']==rows and earlier['cal']['prototypes']['sha256']==fit['prototypes']
    parts=obj['parts']
    assert [len(p['ids'][0]) for p in parts]==[min(obj['bs'],len(rows)-i) for i in range(0,len(rows),obj['bs'])]
    a,c,g=[np.concatenate([p[k] for p in parts],axis=1) for k in ('ids','controls','gaps')]
    assert a.shape==g.shape==(len(names),len(rows),4) and c.shape==(6,len(rows),4)
    assert (g>=0).all() and np.isfinite(g).all() and max(t['error'] for t in parts)<.005
    for ar in (a,c):assert np.issubdtype(ar.dtype,np.integer) and 0<=ar.min()<=ar.max()<151936
    before=np.concatenate([p['ids'][:3] for p in earlier['parts']],axis=1)
    checks=[counts((x!=y).any(1)) for x,y in zip(a[:3],before,strict=True)]
    checks.extend(counts((a[p]!=c[q]).any(1)) for p,q in ((0,0),(0,2),(0,3),(1,4),(2,5)))
    y=np.array([targets(*r) for r in rows])
    gold=np.stack((15+y//100,15+y//10%10,15+y%10,np.full_like(y,198)),2)
    good=(c[:2].transpose(1,0,2)==gold[:,:2]).all((1,2))
    left=np.array(rows)[:,0]
    out=dict(checks=checks,n=counts(good),left=len(np.unique(left[good])),scores={},contrasts={},
             ordinary=[counts(good&(seq==gold[:,j]).all(1)) for seq,j in zip(a[:3],(0,1,1),strict=True)])
    both={}
    rng=np.random.default_rng(9680)
    assert len(names[3:])%2==0
    for idx in range(3,len(names),2):
        p,q=names[idx:idx+2]
        trained,seed,mode,kind,side=obj['recipes'][p]
        k=key_for(trained,seed,kind)
        assert side=='high' and p==k+'_high' and q==k+'_low'
        events={}
        for account in (0,1):
            target=gold[:,2+2*account:4+2*account]
            eq=a[idx:idx+2].transpose(1,0,2)==target
            exact=eq.all(2)
            hits=exact.all(1)
            both[k,account]=hits
            events[str(account)]=dict(raw=counts(hits),high=counts(exact[:,0]&good),low=counts(exact[:,1]&good),
                    tens=counts(eq[:,:,1].all(1)&good),both=counts(hits&good),
                    example=(np.flatnonzero(hits&good)[:3]).tolist())
        out['scores'][k]=events
    for a in (0,1):
        for seed in SEEDS:
            m=key_for(a,seed,'binary')
            out['contrasts'][m]={}
            for label in ('scalar','average','shuffled','opposite'):
                other=key_for(1-a,seed,'binary') if label=='opposite' else key_for(a,seed,label)
                out['contrasts'][m][label]=contrast(left,good,both[m,a],both[other,a],rng)
    return out,both,good


def main(partial=False):
    info,quality,compare,results,controls,stability=[],[],[],[],[],[]
    output={}
    for key in SITES:
        if partial and not (DATA/(key+'_channel_fit.json.gz')).exists():continue
        fit,summary,names=train_counts(key)
        out=output[key]=dict(training=summary)
        for a,s,mode in specs():
            k=key_for(a,s,mode)
            d=summary['fits'][k]
            quality.append([NAMES[key],a,s,mode,*d['acc'],d['both'],*[f'{100*w:.1f}' for w in d['split']],
                            f"{d['loss0']:.3f}",f"{d['loss1']:.3f}"])
        for label,(same,expected) in summary['agreement'].items():
            stability.append([NAMES[key],*label.split('_'),*[f'{100*w:.1f}' for w in (*same,*expected)]])
        print(key,'supplied histories',[(k,v['both']) for k,v in summary['fits'].items()])
        events=[]
        for tag in PROMPTS:
            if partial and not (DATA/(key+'_channel_test_'+tag+'.json.gz')).exists():continue
            r,hits,valid=test_counts(key,tag,fit,names)
            out[tag]=r
            events.append((hits,valid))
            c=summary['checks']
            info.append([NAMES[key],tag.capitalize(),r['n'],r['left'],*r['ordinary'],sum(r['checks'][:3]),sum(r['checks'][3:]),
                         *(f"{q['error']*1e6:.0f}" for q in c),sum(q['changes'] for q in c),
                         *(f"{100*q['relative']:.3f}" for q in c)])
            for k,z in r['scores'].items():
                mode,a,s=k.split('_')
                results.append([NAMES[key],tag.capitalize(),a,s,mode,
                                *[y[t] for y in z.values() for t in ('high','low','tens','both','raw')]])
            for k,contrasts in r['contrasts'].items():
                _,a,s=k.split('_')
                compare.append([NAMES[key],tag.capitalize(),a,s,
                                *[x for z in contrasts.values() for x in (z['wins'],z['loss'])]])
            print(key,tag,info[-1][2:9],{k:(z['0']['both'],z['1']['both']) for k,z in r['scores'].items()
                       if k.startswith('binary') or k.startswith('scalar')})
        if len(events)==2:
            ok=events[0][1]&events[1][1]
            out['common']={}
            for a,s,t in specs():
                k=key_for(a,s,t)
                hits=[x[k,a]&ok for x,g in events]
                same=counts(hits[0]&hits[1])
                out['common'][k]=[counts(ok),counts(hits[0]),counts(hits[1]),same]
                controls.append([NAMES[key],a,s,t,*out['common'][k]])
    for tag,z in [('info',info),('quality',quality),('compare',compare),('common',controls),('stability',stability)]:
        table(tag,z)
    for key in output:
        table('test_'+key,[r for r in results if r[0]==NAMES[key]])
    (DATA.parent/'channel_fits.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main('--partial' in sys.argv)

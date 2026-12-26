"""Reconstruct all allocations. Score both arithmetic accounts on the same outputs."""
import base64
import json
import sys

import numpy as np

from scoring import DATA,load
from checkpoints import MODELS
from channel_plan import (SITES,PROMPTS,FIELDS,grid,panel,masks,digest,settings,weights,targets)

NAMES={'q25':'2.5','q35s':'3.5'}
LABEL={'role':'Mixed','fixed':'Fixed','digit':'Main','soft':'Mean','major':'Majority','block':'Layer',
       'leftskip':'Skip b','rightskip':'Skip d','donor':'Actual','random1':'Random 1',
       'random2':'Random 2','random3':'Random 3','q1':'100','q3':'110','q5':'101','q7':'111'}
LABELS=tuple(k.removesuffix('_high') for k in settings() if k.endswith('_high'))


def array(obj):
    a=np.frombuffer(base64.b64decode(obj['values'],validate=True),'<f4').reshape(obj['shape'])
    assert np.isfinite(a).all() and obj['sha256']==digest(a)
    return a


def counts(v):return int(np.count_nonzero(v))


def row(key,lines):
    (DATA.parents[1]/'tables'/('channel_routes_'+key+'.tex')).write_text(
        ''.join(' & '.join(map(str,l))+r' \\'+'\n' for l in lines))


def audit(key,tag):
    name=key+'_channel_routes_'+tag
    raw=load(name)
    rows=grid()
    assert raw['key']==key and raw['tag']==tag and raw['site']==SITES[key]
    assert raw['cases']==rows and raw['settings']==settings() and list(raw['settings'])==list(settings())
    meta=raw['meta']
    assert (meta['name'],meta['revision'])==MODELS[key]
    assert (meta['dtype'],meta['tf32'],meta['attention'])==('float32',False,'math')
    assert meta['prefix']==PROMPTS[tag] and not meta['bos']
    assert meta['digits']==list(range(15,25)) and meta['nl']==[198]
    cal=raw['cal']
    assert tuple(cal['fields'])==FIELDS and cal['rows']==panel() and cal['histories_error']<.005
    proto=array(cal['prototypes'])
    assert len(np.unique(proto,axis=0))==len(proto)==9
    measured=array(cal['effects'])
    assert measured.shape[0]==len(meta['layers'])-SITES[key]
    allocated=masks(measured)
    assert cal['assignments']=={k:digest(a) for k,a in allocated.items()}
    chosen=weights(measured)
    for k in LABELS:
        x,y=[chosen[k+'_'+t][0] for t in ('high','low')]
        assert np.all(x+y==1) and (x>=0).all() and (y>=0).all()
    # Also verify the time controls and the single-input baselines.
    for k in ('full','actual','q7_high','original','q7_low'):
        c,share,_=chosen[k]
        expect=k not in ('original','q7_low')
        assert (c==expect).all() and (share==expect).all()
    stats=per_layer(measured)
    parts=raw['parts']
    assert [len(b['controls'][0]) for b in parts]==[min(raw['bs'],len(rows)-i) for i in range(0,len(rows),raw['bs'])]
    ctr,a,gap=[np.concatenate([p[k] for p in parts],axis=1) for k in ('controls','ids','gaps')]
    assert ctr.shape==(6,len(rows),4) and a.shape==gap.shape==(len(settings()),len(rows),4)
    assert np.isfinite(gap).all() and (gap>=0).all()
    for seq in (ctr,a):
        assert np.issubdtype(seq.dtype,np.integer) and (seq>=0).all() and (seq<151936).all()
    ref=max(x['error'] for x in parts)
    assert 0<=ref<.005
    repeat=[(a[0],ctr[j]) for j in (0,2,3)]+[(a[1],ctr[4]),(a[2],ctr[5]),(a[1],a[-2]),(a[0],a[-1])]
    mismatches=[counts((x!=y).any(1)) for x,y in repeat]
    assert tuple(settings())[-2:]==('q7_high','q7_low')
    return (rows,dict(zip(settings(),a,strict=True)),ctr[:2],
            dict(error=ref,changes=mismatches,cal_error=cal['histories_error'],layers=stats,
                 prototypes=cal['prototypes']['sha256'],assignment=cal['assignments']['role']))


def per_layer(measured):
    role=masks(measured)['role']
    data=[]
    for i,h in enumerate(role):
        same=(h[0]==h[1])&(h[1]==h[2])
        data.append(dict(channels=h.shape[1],high=h.sum(1).astype(int).tolist(),stable=counts(same),
                         always=counts(h.all(0)),never=counts(~h.any(0))))
    return data


def comparisons(rows,ids,ordinary):
    n=np.array(rows)[:,0]
    index={tuple(row):j for j,row in enumerate(rows)}
    back=[index[a,d,b] for a,b,d in rows]
    y=np.array([targets(*r) for r in rows]).T
    truth=np.stack((15+y//100,15+y//10%10,15+y%10,np.full_like(y,198)),2)
    ordinary_ok=(ordinary==truth[:2]).all((0,2))
    full=(ids['full']==truth[1]).all(1)
    assert np.array_equal(ordinary_ok,ordinary_ok[back])
    subsets={'all':np.ones_like(full),'eligible':ordinary_ok,'either':ordinary_ok&full&full[back]}
    ordinary_summary={name:{k:counts(mask&(ids[k]==truth[j]).all(1))
                      for k,j in zip(list(settings())[:5],(0,1,1,0,1),strict=True)}
                      for name,mask in subsets.items()}
    out={'n':{k:counts(m) for k,m in subsets.items()},'ordinary':ordinary_summary,
         'left':len(set(n[ordinary_ok].tolist())),'scores':{},'examples':{}}
    paired={}
    for s in LABELS:
        h,l=[ids[s+'_'+t] for t in ('high','low')]
        exact=np.stack([h,l])[:,None]==truth[None]
        correct=exact.all(-1)
        both=correct[0,2]&correct[1,3]
        paired[s]=both
        digits=exact[0,2]&exact[1,3]
        masks={'high':correct[0,2],'low':correct[1,3],'both':both,'reverse':correct[1,2]&correct[0,3],
               'tens':digits[:,1],'other':correct[0,4]&correct[1,5],
               'first':digits[:,0],'units':digits[:,2],
               'otherten':exact[0,4,:,1]&exact[1,5,:,1],
               'ordinary':correct[0,1]&correct[1,0],'wrong':correct[0,0]&correct[1,1]}
        out['scores'][s]={k:{col:counts(m&z) for col,z in masks.items()} for k,m in subsets.items()}
        example=np.flatnonzero(ordinary_ok&both)
        if len(example):
            i=int(example[0])
            out['examples'][s]=dict(row=i,case=rows[i],targets=y[:,i].tolist(),h=h[i].tolist(),l=l[i].tolist())
    for s,u in paired.items():
        ans=out['scores'][s]['eligible']
        ans['diff']=counts(ordinary_ok&paired['role']&~u)
        ans['gain']=counts(ordinary_ok&~paired['role']&u)
    out['random']={'any':counts(ordinary_ok&np.logical_or.reduce([paired['random'+str(i)] for i in (1,2,3)]))}
    return out,paired['role']&ordinary_ok,ordinary_ok


def main(partial=False):
    checks,layers,results,secondary=[],[],[],[]
    all_records={}
    for key in SITES:
        if partial and not (DATA/(key+'_channel_routes_original.json.gz')).is_file():continue
        fixed=None
        events=[]
        r=all_records[key]={}
        for tag in PROMPTS:
            if partial and not (DATA/(key+'_channel_routes_'+tag+'.json.gz')).is_file():continue
            rows,ids,native,verify=audit(key,tag)
            if fixed is None:
                fixed=verify
                for i,l in enumerate(verify['layers']):
                    layers.append([NAMES[key],i+SITES[key],l['channels'],*l['high'],l['stable'],l['always'],l['never']])
            assert all(verify[k]==fixed[k] for k in ('layers','prototypes','assignment'))
            d,both,ok=comparisons(rows,ids,native)
            events.append((both,ok))
            r[tag]=dict(d,checks=verify)
            start=[NAMES[key],tag.capitalize()]
            counts=d['n']
            controls=d['ordinary']['eligible']
            checks.append([*start,counts['eligible'],d['left'],counts['either'],*controls.values(),
                           f"{verify['error']*1e6:.0f}",*verify['changes']])
            for s,v in d['scores'].items():
                a=v['eligible']
                results.append([*start,LABEL[s],*[a[k] for k in ('high','low','both','reverse','other','tens','otherten')],
                                v['all']['both'],v['either']['both'],a['gain'],a['diff']])
                secondary.append([*start,LABEL[s],*[a[k] for k in ('first','tens','units','both','ordinary','wrong')],
                                  *[v['all'][k] for k in ('high','low','tens','both','other')]])
            print(key,tag,checks[-1][2:])
            print({k:(v['eligible']['both'],v['eligible']['tens']) for k,v in d['scores'].items()})
        if len(events)==2:
            both=sum(events[0][0]&events[1][0])
            shared=sum(events[0][1]&events[1][1])
            r['repeat']=[int(both),int(shared)]
            print(key,'repeat',r['repeat'])
    row('checks',checks)
    row('layers',layers)
    for k,rows in [('scores',results),('other',secondary)]:
        for key in all_records:row(k+'_'+key,[r for r in rows if r[0]==NAMES[key]])
    (DATA.parent/'channel_routes.json').write_text(json.dumps(all_records,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main('--partial' in sys.argv)

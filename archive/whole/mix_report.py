"""Audit every Granite interaction mask and the independent generation replay."""
import json
import sys
from math import comb

import numpy as np

from measure import table,count
from holdout import paired
from scheme import MODELS,load,answer
from mix_plan import (ROOT,KEYS,SITES,BITS,FULL,BASE,PARTS,PREFIXES,rows,
                      settings,choose,plans,name)


def label(k):return {'g41':'4.1','g42':'4.2'}[k]


def allocations(values):
    """Exact Shapley contributions, also valid for negative changes in hits."""
    sites=len(SITES)
    ids=np.arange(FULL+1)
    out={}
    for site,bit in BITS.items():
        other=ids[(ids&bit)==0]
        w=np.asarray([1/(sites*comb(sites-1,int(i).bit_count())) for i in other])
        assert np.isclose(w.sum(),1.)
        out[site]=float((values[other+bit]-values[other])@w)
    assert np.isclose(sum(out.values()),values[FULL]-values[0],rtol=1e-9,atol=1e-9)
    return out


def mask_text(bitset):
    return ','.join(k for k,v in BITS.items() if v&bitset)


def check_ids(x):
    assert np.issubdtype(x.dtype,np.integer)
    assert (x>=0).all() and (x<100352).all()


def run(key,tag,choices):
    raw=load('mixing_'+key,tag)
    meta=raw['meta']
    assert raw['key']==key and raw['tag']==tag and raw['choice']==settings(key)
    assert tuple(raw['sites'])==SITES and raw['cases']==rows(tag)
    assert (meta['name'],meta['revision'])==MODELS[key][:2]
    assert (meta['prefix'],meta['dtype'],meta['tf32'],meta['attention'])==(PREFIXES[tag],'float32',False,'math')
    ref=load(key,'combine')
    for k in ('answers','nl','heads','layers','residual_multiplier','logits_scaling'):
        assert meta[k]==ref['meta'][k]
    parts=raw['parts']
    bs=raw['bs']
    n,b,m,d=np.asarray(raw['cases']).T
    assert [len(t['ordinary']) for t in parts]==[min(bs,len(n)-i) for i in range(0,len(n),bs)]
    def collect(k):return np.concatenate([x[k] for x in parts])
    ordinary,ids,gap=[collect(k) for k in ('ordinary','ids','margins')]
    assert ordinary.shape==(len(n),len(BASE),2)
    assert ids.shape==gap.shape==(len(n),FULL+1)
    check_ids(ordinary)
    check_ids(ids)
    assert np.isfinite(gap).all()
    assert np.array_equal(ordinary[:,0],ordinary[:,-1])
    expected=np.stack([answer(meta,v) for v in (n*b,m*b,n*d,m*d)],1)
    target=expected[:,3]
    ok=(ordinary[:,:4]==expected).all((1,2))
    test=np.ones(len(n),bool) if tag=='dev' else ok
    assert test.any()
    hits=ids==target[:,0:1]
    assert np.array_equal(hits[gap!=0],gap[gap!=0]>0)
    sums=('winner','same','matched')
    checks={k:(sum if k in sums else max)(t['checks'][k] for t in parts) for k in parts[0]['checks']}
    assert max(checks[k] for k in ('start','function','linear','joint'))<.003
    assert checks['winner']==count(ids[:,-1]!=ordinary[:,6,0])
    for x in parts:
        assert tuple(x['terms'])==SITES
        for site,t in x['terms'].items():
            assert set(t)==({'source','response','cross'} if site[0]=='M' else {'source','response'})
            for y in t.values():assert len(y)==len(x['ordinary']) and np.isfinite(y).all()
    if tag=='dev':
        assert not raw['plan'] and not choices
        choices=choose(ids,gap,target[:,0])
    assert choices==raw['selected']
    counts=hits[test].sum(0)
    margins=gap[test].mean(0)
    out=dict(checks=checks,size=len(n),eligible=count(ok),chosen=choices,den=count(test),
             selected={k:mask_text(v) for k,v in choices.items()},
             all_left=len(set(n[test])),all_goals=len(set((m*d)[test])),
             hits_phi=allocations(counts),margin_phi=allocations(margins),
             scan={},only={},omit={})
    for k,v in dict(on=FULL,off=0,**choices).items():
        out['scan'][k]=dict(total=int(counts[v]),raw=count(hits[:,v]),kept=count(test&hits[:,FULL]&hits[:,v]),
                            margin=float(margins[v]))
    for site,bit in BITS.items():
        out['only'][site]=int(counts[bit])
        out['omit'][site]=int(counts[FULL^bit])
    if tag=='dev':return out
    jobs=plans(choices)
    assert raw['plan']=={k:list(v) for k,v in jobs.items()}
    answers=collect('answers')
    check_ids(answers)
    assert answers.shape==(len(n),len(jobs),2)
    assert checks['same']==count((answers[:,0]!=ordinary[:,6]).any(1))
    diffs={k:np.flatnonzero(answers[:,j,0]!=ids[:,v]).tolist()
           for j,(k,(mode,v)) in enumerate(jobs.items()) if mode=='mask'}
    assert sum(map(len,diffs.values()))==checks['matched']
    out['disagreements']={k:v for k,v in diffs.items() if v}
    free={}
    success=(answers==target[:,None]).all(-1)
    full=success[:,0]
    for j,k in enumerate(jobs):
        exact=success[:,j]
        number=answers[:,j,0]==target[:,0]
        match=(answers[:,j]==answers[:,0]).all(-1)
        free[k]=dict(raw=count(exact),number=count(number&ok),hits=count(exact&ok),
                     kept=count(ok&exact&full),same=count(ok&match),
                     gain=count(ok&exact&~full),loss=count(ok&~exact&full))
    out['replay']=free
    def compare(a,b):
        left,right=[success[:,list(jobs).index(k)] for k in (a,b)]
        return paired(n[ok],left[ok],right[ok])
    out['comparison']={'add-base':compare('both_M34','hold_base'),
                       'on-add':compare('full','both_M34'),'on-off':compare('full','off')}
    for site in SITES:
        out['comparison'][site]=compare('omit_'+site,'stop_'+site)
    if tag=='original':
        assert ref['cases']==raw['cases']
        ids=ref['ids']
        ref_ok=(np.stack([ids[k] for k in ('base','X','Y','goal')],1)==expected).all((1,2))
        out['bf16']={k:count(((ordinary[:,i]!=ids[k]).any(-1))) for i,k in enumerate(
            ('base','X','Y','goal','left','right','joint','sham'))}
        out['both_n']=count(ok&ref_ok)
        out['both_success']=count(ok&ref_ok&full&(ids['joint']==target).all(-1))
    # Illustrations are selected after scoring, from the first eligible hit
    # lost by dropping the largest source and by clamping M34 to baseline.
    main=max(out['hits_phi'],key=out['hits_phi'].get)
    listing=['full','hold_base','both_M34','off','omit_'+main,'stop_'+main]
    hit={k:success[:,list(jobs).index(k)] for k in listing}
    q=np.flatnonzero(ok&full&~hit['hold_base']&hit['both_M34']&~hit['omit_'+main])
    if len(q):
        i=int(q[0])
        out['illustration']=dict(row=i,inputs=raw['cases'][i],source=main,
              outputs={k:answers[i,list(jobs).index(k)].tolist() for k in listing})
    return out


def save(results):
    checks,choices,sites,replay,paired_rows=[],[],[],[],[]
    def signed(x,d=1):
        s=f"{x:.{d}f}"
        return s.lstrip('-') if float(s)==0 else s
    for key,panel in results.items():
        for tag,r in panel.items():
            start=[label(key),tag.capitalize()]
            ck=r['checks']
            checks.append([*start,r['size'],r['eligible'],r['all_left'],r['all_goals'],
                *[f"{ck[k]*1000000:.0f}" for k in ('start','function','linear','joint')],
                *[ck.get(k,'--') for k in ('winner','same','matched')]])
            for k,y in r['scan'].items():
                choices.append([*start,k,r['selected'].get(k,'--'),r['den'],y['total'],y['kept'],y['raw'],f"{y['margin']:.2f}"])
            if tag=='dev':continue
            a=r['replay']
            for site in SITES:
                sites.append([*start,site,signed(r['hits_phi'][site]),signed(r['margin_phi'][site],2),
                      r['only'][site],r['omit'][site],*[a[p+'_'+site]['hits'] for p in ('only','omit','stop','both')],
                      a['minus_'+site]['hits'] if site[0]=='M' else '--'])
            for k in ('full','hold_base','hold_left','hold_right','both_M34','off','single',
                      'p90','p95','p99','just_all','minus_all','stop_all'):
                replay.append([*start,k.replace('_',' '),r['eligible'],
                               *[a[k][field] for field in ('number','hits','raw','kept','gain','loss','same')]])
            for k in ('add-base','on-add','on-off'):
                z=r['comparison'][k]
                paired_rows.append([*start,k,z['n'],z['gain'],z['loss'],
                                    *[signed(t*100) for t in (z['difference'],*z['interval'])]])
    for k,body in (('checks',checks),('choice',choices),('sites',sites),('free',replay),('paired',paired_rows)):
        table('mix_'+k,body)
    (ROOT/'mixing.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


def main(partial=False):
    results={}
    for key in KEYS:
        chosen={}
        for tag in PARTS:
            if partial and not (ROOT/'data'/(name(key,tag)+'.json.gz')).is_file():continue
            r=results.setdefault(key,{})[tag]=run(key,tag,chosen)
            chosen=r['chosen']
            print(key,tag,r['den'],r['selected'],[r['scan'][k]['total'] for k in ('off','on','p95')])
            print('contribution',{k:round(v,2) for k,v in r['hits_phi'].items()})
            if tag!='dev':
                print('free',{k:r['replay'][k]['hits'] for k in ('full','hold_base','both_M34','off','p95','just_all')})
    save(results)


if __name__=='__main__':main('--partial' in sys.argv)

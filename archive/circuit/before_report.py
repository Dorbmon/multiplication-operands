"""Verify head selection, compute copy and multiplication counts, check switches."""
import gzip
import json
import sys
from math import comb

import numpy as np
from before_plan import (HERE,development,test,BACKGROUND,PROMPTS,BLOCKS,plans,select,
                         references,repeats,exact,read)
from conflict_report import parse,load,readout,count,bootstrap
from partition_report import REV


def table(k,lines):
    (HERE.parent/'tables'/f'before_{k}.tex').write_text(
        ''.join(' & '.join(map(str,r))+r' \\'+'\n' for r in lines))


def validate(tag,chosen):
    with gzip.open(HERE/'data'/f'before_{tag}.json.gz') as f:raw=json.load(f)
    rows=development() if tag=='dev' else test()
    assert raw['tag']==tag and raw['rows']==rows and raw['prefix']==PROMPTS['original' if tag=='dev' else tag]
    assert raw['background']=={k:list(v) for k,v in BACKGROUND.items()} and raw['chosen']==chosen
    meta=raw['meta']
    assert (meta['model'],meta['revision'])==('Qwen/Qwen2.5-0.5B',REV)
    assert meta['dtype']=='torch.float32' and meta['attention']=='math' and not meta['tf32']
    assert all(max(v)<.002 for t in raw['checks'].values() for v in t.values())
    plan=plans(chosen)
    names=list(plan)
    assert raw['plan']=={k:list(v) for k,v in plan.items()} and list(raw['plan'])==names
    if tag!='dev':earlier=load('conflict',tag)
    scores=[]
    checks={}
    for k in BACKGROUND:
        parts=[r[k] for r in raw['parts']]
        assert [len(p['ids']) for p in parts]==[min(raw['bs'],len(rows)-i)
                                                 for i in range(0,len(rows),raw['bs'])]
        ids,gaps=read(parts,'ids'),read(parts,'gap')
        assert ids.shape==gaps.shape==(len(rows),len(plan),4)
        assert np.issubdtype(ids.dtype,np.integer) and ids.min()>=0 and ids.max()<151936
        assert np.isfinite(gaps).all() and gaps.min()>=0
        check=checks[k]=dict(rebuild=max(r['error'] for r in parts),reference={},internal={})
        assert check['rebuild']<.0001
        if tag!='dev':
            previous=readout([p[k] for p in earlier['parts']])
            for a,b in references().items():
                y=ids[:,names.index(a)]
                z=previous[:,list(earlier['plans']).index(b)]
                check['reference'][a]=[count((y!=z).any(1)),count(parse(y)!=parse(z))]
            for a,b in repeats(chosen).items():
                y,z=[ids[:,names.index(t)] for t in (a,b)]
                check['internal'][a]=[count((y!=z).any(1)),count(parse(y)!=parse(z))]
        scores.append(parse(ids))
        assert np.array_equal(scores[-1]==np.prod(rows,1)[:,None],exact(ids,rows))
    return raw,np.stack(scores),checks


def attribution(u):
    assert len(u)==16
    effect=[]
    for k in range(4):
        bit=1<<k
        effect.append(sum((u[i+bit]-u[i])/(4*comb(3,i.bit_count())) for i in range(16) if i&bit==0))
    assert np.isclose(sum(effect),u[15]-u[0])
    return [float(x) for x in effect]


def analyze(tag,chosen):
    raw,y,checks=validate(tag,chosen)
    n,b=np.asarray(raw['rows']).T
    if tag=='dev':chosen=select(raw)
    names=list(raw['plan'])
    j=names.index
    correct=y==(n*b)[None,:,None]
    copied=y==n[None,:,None]
    assert not np.any(correct&copied&(b>1)[None,:,None])
    outputs=dict(chosen=chosen,checks=checks,n=len(n),distinct=len(set(n)),groups={})
    for subset,filt in [('all',n>0),('one',b==1),('other',b>1)]:
        out=outputs['groups'][subset]=dict(n=count(filt),left=len(set(n[filt])),arms={},
                                             ranks={},changes={},effects={})
        hit=correct[:,filt].all(0)
        copy=copied[:,filt].all(0)
        for i,key in enumerate(names):
            def fields(score,z):return [count(w) for w in [*score[:,filt,i],z[:,i]]]
            out['arms'][key]={'exact':fields(correct,hit),'left':fields(copied,copy)}
        for layer in BLOCKS:
            rank=[]
            for h in range(14):
                u,v=[out['arms'][f'{p}{layer}h{h}']['exact'][2] for p in ('give','drop')]
                rank.append([h,u,v,u-v])
            rank.sort(key=lambda a:(-a[-1],a[0]))
            out['ranks'][layer]=rank
        if tag=='dev':
            if subset=='all':assert chosen==[out['ranks'][layer][0][0] for layer in BLOCKS]
            continue
        for a,c in [('m01_15','fixed'),('match','m10_15'),('onlypair','fixed'),('match','droppair'),
                    ('onlypair','m01_15'),('rest','fixed'),('match','m12_15'),
                    ('m21_15','m21_0'),('match','m21_0'),('m01_10','fixed'),('m01_5','fixed'),
                    ('match','m10_10'),('match','m10_5')]:
            for name,s in [('exact',hit),('left',copy)]:
                x,z=s[:,j(a)],s[:,j(c)]
                out['changes'][f'{a}/{c}/{name}']=[count(x&~z),count(z&~x),*bootstrap(n[filt],x,z)]
        for p in ['01','10','12','21']:
            out['effects'][p]={name:attribution([count(s[:,j(f'm{p}_{a}')]) for a in range(16)])
                               for name,s in [('exact',hit),('left',copy)]}
    return outputs


def main(partial=False):
    result={}
    chosen=None
    tags=('dev',*PROMPTS)
    head={i:[] for i in BLOCKS}
    tests,arms,adjust,checks=[],[],[],[]
    factors={v:[] for v in ['01','10','12','21']}
    for tag in tags:
        if partial and not (HERE/'data'/f'before_{tag}.json.gz').exists():break
        r=result[tag]=analyze(tag,chosen)
        chosen=r['chosen']
        print(tag,chosen,{k:v[:2] for k,v in r['groups']['all']['ranks'].items()})
        for back,q in r['checks'].items():
            row=[tag.capitalize(),back,r['n'],r['distinct'],f"{1e6*q['rebuild']:.2f}"]
            for k in ('reference','internal'):
                row.extend(np.sum(list(q[k].values()),axis=0).tolist() if q[k] else ['--','--'])
            checks.append(row)
            print(*row)
        for i in BLOCKS:
            rows={v[0]:v[1:] for v in r['groups']['all']['ranks'][i]}
            for h in range(14):
                if tag=='dev':head[i].append([i,h])
                head[i][h]+=rows[h]
        if tag=='dev':continue
        tagshort=tag[0].upper()
        front=r['groups']['all']
        for k in ['fixed','match','onlypair','droppair','rest','m01_15','m10_15','m12_15','m21_15','m21_0']:
            a=front['arms'][k]
            name=k.replace('_','.')
            non=r['groups']['other']['arms'][k]
            arms.append([tagshort,name,*a['exact'],r['groups']['one']['arms'][k]['exact'][2],
                         *non['exact'],*non['left']])
            print(k,*arms[-1][2:])
        for pref in factors:
            for index in range(16):
                score=f'm{pref}_{index}'
                other=r['groups']['other']['arms'][score]
                factors[pref].append([tagshort,*[(index>>j)&1 for j in range(4)],
                            *front['arms'][score]['exact'],r['groups']['one']['arms'][score]['exact'][2],
                            other['exact'][2],*other['left']])
            for subset in ('all','one','other'):
                part=r['groups'][subset]
                for name in (('exact','left') if subset=='other' else ('exact',)):
                    vals=part['effects'][pref][name]
                    start,end=[part['arms'][f'm{pref}_{j}'][name][2] for j in (0,15)]
                    adjust.append([tagshort,pref,subset,name,start,end,*[f'{v:.1f}' for v in vals]])
        for subset in ('all','other'):
            part=r['groups'][subset]
            for name,values in part['changes'].items():
                u,v,m=name.split('/')
                if m=='left' and (subset!='other' or not ('m12' in name or 'm21' in name)):continue
                tests.append([tagshort,subset,u.replace('_','.'),v.replace('_','.'),m,*values[:2],
                              *[f'{x:.1f}' for x in values[2:]]])
    if len(result)==3:
        table('ranks',head[10]+head[14])
        for k,body in factors.items():table(k,body)
        for k,body in [('scores',arms),('changes',tests),('effects',adjust),('checks',checks)]:table(k,body)
    (HERE/'before.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main('--partial' in sys.argv)

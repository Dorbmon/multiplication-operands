"""Recheck the independent caches and each individual depth switch."""
import gzip
import json
from math import comb
import sys

import numpy as np

from partition_plan import HERE,BLOCKS,BACKGROUND,PROMPTS,MODES,NAMES,test,plans
from chain_report import snapshot,parse,seq,same,count,GOALS
from upper_cpu import REV

FOCUS=('0','7','56','9','18','36','45','23','58','63',
       'sign','plus','together','actual')
LABELS=('Neither','Left','Right','Early','16','Late','Except 16','Right 16','Left 16',
        'All','Sign and R','Plus sign','Joint R','Joint and sign')


def emit(name,data):
    text=''.join(' & '.join(map(str,r))+r' \\'+'\n' for r in data)
    (HERE.parent/'tables'/f'partition_{name}.tex').write_text(text)


def readout(values):
    ids,gap=[np.concatenate([x[k] for x in values]) for k in ('ids','gap')]
    assert ids.shape==gap.shape and len(ids)==539 and ids.shape[-1]==4
    assert np.issubdtype(ids.dtype,np.integer) and (ids>=0).all() and (ids<151936).all()
    assert np.isfinite(gap).all() and (gap>=0).all()
    return ids


def sequences(ids):return [seq(t) for t in ids.tolist()]


def contributions(totals):
    assert len(totals)==64
    assign=[]
    for j in range(6):
        bit=1<<j
        diff=sum((totals[i+bit]-totals[i])/(6*comb(5,i.bit_count())) for i in range(64) if not i&bit)
        assign.append(diff)
    assert abs(sum(assign)-(totals[63]-totals[0]))<1e-7
    return assign


def counts(ids,native):
    answers=sequences(ids)
    good=same(answers,GOALS)
    ordinary=same(native,GOALS)
    agree=same(native,answers)
    return dict(correct=count(good),shared=count(good&ordinary),gain=count(good&~ordinary),
                loss=count(ordinary&~good),same=count(agree),errors=count(agree&~ordinary),
                first=int(sum(x[0]==y[0] for x,y in zip(answers,GOALS))))


def analyze(tag):
    raw=json.load(gzip.open(HERE/'data'/f'partition_{tag}.json.gz'))
    assert raw['tag']==tag and raw['prefix']==PROMPTS[tag] and raw['rows']==test()
    assert raw['meta']['model']=='Qwen/Qwen2.5-0.5B' and raw['meta']['revision']==REV
    assert raw['meta']['dtype']=='torch.float32' and not raw['meta']['tf32'] and raw['meta']['attention']=='math'
    assert raw['background']=={k:list(t) for k,t in BACKGROUND.items()}
    assert raw['plans']==json.loads(json.dumps({k:plans(k) for k in MODES}))
    assert all(max(v)<.002 for t in raw['checks'].values() for v in t.values())
    steps=raw['parts']
    assert [len(x['native']['ids']) for x in steps]==[min(raw['bs'],539-i) for i in range(0,539,raw['bs'])]
    earlier=snapshot('chain_'+tag)
    assert earlier['rows']==raw['rows'] and earlier['demonstrations']==raw['prefix']
    native=readout([p['native'] for p in steps])
    ref=sequences(native)
    status=dict(ordinary=count(same(ref,GOALS)),numpy=count(~same(ref,parse(earlier['native']))),
                full_numpy=count((native!=np.asarray(earlier['native']['ids'])).any(1)),
                checks=raw['checks'],runs={})
    for mode in MODES:
        keys=list(plans(mode))
        assert keys==list(raw['plans'][mode])
        rec=status['runs'][mode]={}
        both=[]
        for k in BACKGROUND:
            y=readout([p['runs'][k][mode] for p in steps])
            assert y.shape==(539,len(keys),4)
            # Distinct nominal arms can imply the same set of changed entries.
            # Check every repetition at all four predicted tokens.
            duplicate=0
            groups={}
            for j,(label,config) in enumerate(plans(mode).items()):
                first=groups.setdefault(config,j)
                duplicate+=count((y[:,first]!=y[:,j]).any(1))
            fixed=len(set(sequences(y[:,0])))
            assert fixed==1
            if mode=='token':other=native
            else:other=np.asarray(earlier['conditions'][k]['all']['ids'])
            idx=keys.index('actual') if mode=='token' else keys.index('18')
            unchanged={'stop':count(~same(sequences(y[:,idx]),sequences(other))),
                       'four':count((y[:,idx]!=other).any(1))}
            data={label:counts(y[:,j],ref) for j,label in enumerate(keys)}
            phi=contributions([data[str(j)]['correct'] for j in range(64)])
            rec[k]=dict(all=data,checks=unchanged,duplicates=duplicate,phi=phi)
            both.append(y)
        shared={}
        for j,label in enumerate(keys):
            a,b=[sequences(x[:,j]) for x in both]
            first,second=same(a,GOALS),same(b,GOALS)
            agree=same(a,b)
            shared[label]=dict(correct=count(first&second),same=count(agree),errors=count(agree&~first),
                               one=count(first^second))
        rec['both']=dict(all=shared,phi=contributions([shared[str(j)]['correct'] for j in range(64)]))
    return status


def main(partial=False):
    records={}
    focused,phi,blocks,checks,all64=[],[],[],[],[]
    for tag in PROMPTS:
        if partial and not (HERE/'data'/f'partition_{tag}.json.gz').exists():continue
        d=records[tag]=analyze(tag)
        print(tag,'native',d['ordinary'],d['numpy'])
        for mode in MODES:
            s=d['runs'][mode]
            start=[tag.capitalize(),mode]
            def house(k):
                return [s[b]['all'][k]['correct'] for b in (*BACKGROUND,'both')]
            print(mode,[(v,*house(k)) for k,v in zip(FOCUS,LABELS) if k in s['both']['all']])
            for key in (*BACKGROUND,'both'):
                phi.append([*start,key,*(f"{round(y,1) or 0.:.1f}" for y in s[key]['phi']),
                            s[key]['all']['0']['correct'],s[key]['all']['63']['correct']])
                if key=='both':continue
                checks.append([*start,key,d['ordinary'],d['numpy'],d['full_numpy'],s[key]['duplicates'],
                               s[key]['checks']['stop'],s[key]['checks']['four']])
            for k,label in zip(FOCUS,LABELS,strict=True):
                if k not in s['both']['all']:continue
                focused.append([*start,label,*house(k),s['both']['all'][k]['same'],s['both']['all'][k]['errors'],
                                *[s[b]['all'][k][m] for b in BACKGROUND for m in ('same','errors')]])
    for i in BLOCKS:
        blocks.append([i,*[ds['runs'][mode]['both']['all'][p+str(i)]['correct'] for ds in records.values()
                            for mode in MODES for p in ('give','drop')]])
    for i in range(64):
        left,right=[''.join(t for j,t in enumerate('EML') if k&(1<<j)) or '--' for k in (i&7,i>>3)]
        all64.append([left,right,*[ds['runs'][mode][k]['all'][str(i)]['correct'] for ds in records.values()
                               for mode in MODES for k in (*BACKGROUND,'both')]])
    for k,y in (('selected',focused),('phi',phi),('blocks',blocks),('checks',checks),
                ('early',all64[:32]),('late',all64[32:])):emit(k,y)
    (HERE/'partition.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main('--partial' in sys.argv)

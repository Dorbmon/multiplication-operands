"""Check every matched intervention and score free answers under both backgrounds."""
import gzip
import json
import sys

from access_plan import (HERE,test,BACKGROUND,MODES,PROMPTS,designs,references,HEADS,
                         dependencies)
from partition_report import (readout,sequences,same,GOALS,count,contributions,REV,
                              plans)


def table(key,rows):
    text=''.join(' & '.join(map(str,row))+' \\\\ \n' for row in rows)
    (HERE.parent/'tables'/('access_'+key+'.tex')).write_text(text)


def load(stem,tag):
    with gzip.open(HERE/'data'/f'{stem}_{tag}.json.gz') as f:
        raw=json.load(f)
    assert raw['tag']==tag and raw['rows']==test() and raw['prefix']==PROMPTS[tag]
    assert raw['background']=={k:list(t) for k,t in BACKGROUND.items()}
    meta=raw['meta']
    assert (meta['model'],meta['revision'])==('Qwen/Qwen2.5-0.5B',REV)
    assert meta['dtype']=='torch.float32' and meta['attention']=='math' and not meta['tf32']
    assert all(max(v)<.002 for t in raw['checks'].values() for v in t.values())
    return raw


def verify_plan():
    # Check that projecting the lower states at each location realizes
    # exactly the advertised switches. Owners must never cross histories.
    cases=list(designs().values())
    layers,owners,x,q,kv=dependencies(cases)
    for i,(blocks,a,h,y) in enumerate(cases):
        assert len(h)==len(q[i])==14
        for ix,src in zip([x[i],*q[i],kv[i]],[a,*h,y],strict=True):
            l,o,r,joint=layers[ix]
            assert owners[ix]==i and not o and not joint
            assert l==(blocks if src&1 else ()) and r==(blocks if src&2 else ())


def analyze(tag):
    poses=designs()
    keys=list(poses)
    raw=load('access',tag)
    assert raw['plans']==json.loads(json.dumps(poses)) and list(raw['plans'])==keys
    src=load('partition',tag)
    assert src['plans']==json.loads(json.dumps({m:plans(m) for m in MODES}))
    result={}
    for mode in MODES:
        checks={}
        obs=[]
        for back in BACKGROUND:
            parts=[p[back][mode] for p in raw['parts']]
            assert [len(p['ids']) for p in parts]==[min(raw['bs'],539-i) for i in range(0,539,raw['bs'])]
            ys=readout(parts)
            ref=readout([p['runs'][back][mode] for p in src['parts']])
            assert ys.shape==(539,len(keys),4)
            diffs=checks[back]={}
            for k,v in references().items():
                a=ys[:,keys.index(k)]
                b=ref[:,list(plans(mode)).index(v)]
                diffs[k]={'four':count((a!=b).any(1)),
                          'parsed':count(~same(sequences(a),sequences(b)))}
            obs.append(ys)
        hits={}
        scores={}
        joint={}
        for j,k in enumerate(keys):
            a,b=[sequences(w[:,j]) for w in obs]
            left,right=same(a,GOALS),same(b,GOALS)
            joint[k]=left&right
            hits[k]={name:count(z) for name,z in zip((*BACKGROUND,'both'),[left,right,joint[k]],strict=True)}
            scores[k]=dict(**hits[k],same=count(same(a,b)),shared_error=count(same(a,b)&~left))
        for k in keys:
            for c in ['0','63']:
                scores[k]['v'+c]=dict(win=count(joint[k]&~joint[c]),loss=count(~joint[k]&joint[c]))
        marginal={b:contributions([hits[str(i)][b] for i in range(64)]) for b in (*BACKGROUND,'both')}
        result[mode]=dict(sites=scores,phi=marginal,checks=checks)
    return result


def main(partial=False):
    verify_plan()
    runs={}
    phi,check,focus=[],[],[]
    names={'0':'None','21':'Left','42':'Right','3':'Skip','12':'Query','48':'Memory',
           '15':'Skip Q','51':'Skip M','60':'Q M','63':'All'}
    for tag in PROMPTS:
        if partial and not (HERE/'data'/f'access_{tag}.json.gz').exists():continue
        runs[tag]=analyze(tag)
        for mode,u in runs[tag].items():
            start=[tag.capitalize(),mode]
            print(tag,mode,{label:u['sites'][k]['both'] for k,label in names.items()})
            for b,vec in u['phi'].items():
                phi.append([*start,b,*(f'{round(v,1) or 0.:.1f}' for v in vec),
                            u['sites']['0'][b],u['sites']['63'][b]])
            for b,d in u['checks'].items():
                check.append([*start,b,*[y['four'] for y in d.values()],sum(y['parsed'] for y in d.values())])
            for k,label in names.items():
                r=u['sites'][k]
                focus.append([*start,label,*[r[b] for b in (*BACKGROUND,'both','same','shared_error')],
                              *[r['v'+q][a] for q in ('0','63') for a in ('win','loss')]])
    allsets=[u['sites'] for source in runs.values() for u in source.values()]
    def select(names):
        return [u[k]['both'] for u in allsets for k in names]
    headrows=[]
    for h in HEADS:
        headrows.append([h,*select([p+h for p in ('give','rest','keep','drop')])])
    blocks=[]
    for k in range(8):
        blocks.append([*(int(bool(k&1<<i)) for i in range(3)),
                       *select([f'b10m{k}',f'b14m{k}',str(sum(3<<(2*i) for i in range(3) if k&1<<i))])])
    labels=['--','L','R','LR']
    grid=[]
    for j in range(64):
        grid.append([*[labels[j>>(2*t)&3] for t in range(3)],
                     *[u[str(j)][b] for u in allsets for b in (*BACKGROUND,'both')]])
    for name,body in [('phi',phi),('checks',check),('focus',focus),('heads',headrows),('blocks',blocks),
                      ('first',grid[:32]),('last',grid[32:])]:table(name,body)
    (HERE/'access.json').write_text(json.dumps(runs,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main('--partial' in sys.argv)

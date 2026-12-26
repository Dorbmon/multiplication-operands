"""Separate high and low multipliers within an equation, using two reads."""
import itertools
import numpy as np
from panel import DEV, EXCLUDE
from scoring import load

SITES={'q25':(16,16),'q35s':(15,19),'q35m':(19,23),'q35b':(19,23)}

def cases(stage):
    assert stage in ['dev','test']
    out=[]
    for n in range(10,100):
        if (n//10 in DEV)!=(stage=='dev'):continue
        a,u=divmod(n,10)
        for b,d in itertools.permutations(range(1,10),2):
            if (n,b) in EXCLUDE or (n,d) in EXCLUDE:continue
            y=[10*a*p+u*q for p in (b,d) for q in (b,d)]
            if min(y)<100 or len({v//10%10 for v in y})<4 or y[0]%10==y[3]%10:continue
            out.append([n,b,d])
    assert len(out)==(586 if stage=='dev' else 1048)
    return out

def predictions(rows):
    return dict(clean=[n*b for n,b,d in rows],target=[n*d for n,b,d in rows],
                high=[(n-n%10)*d+n%10*b for n,b,d in rows],
                low=[(n-n%10)*b+n%10*d for n,b,d in rows])

def plans(masks):
    # Each read gets one bit per position, in E, tens, units order.
    out={'null':[0,0],'both':[7,7]}
    for m in masks:
        high=[(m>>i)&3 for i in (0,2)]
        out[f'high{m}']=high
        out[f'low{m}']=[7-t for t in high]
    return out

def scores(o):
    numbers=predictions(o['cases'])
    meta=o['meta']
    y={k:np.asarray([[meta['digits'][int(t)]for t in str(v)]+meta['nl'] for v in yy]) for k,yy in numbers.items()}
    outcomes=np.array(list(y.values()))
    assert np.all(np.diff(np.sort(outcomes[:,:,1],axis=0),axis=0)>0)
    same=(outcomes[:,:,0]==outcomes[:1,:,0]).all(0)
    rows=np.array(o['cases'])
    assert set(o['ids'])==set(o['plans'])|{'clean','target'}
    ids={k:np.asarray(v) for k,v in o['ids'].items()}
    assert all(t.shape==y['clean'].shape for t in ids.values())
    assert np.array_equal(ids['null'],ids['clean'])
    hit={k:{q:(a==b).all(1) for q,b in y.items()}for k,a in ids.items()}
    ok=hit['clean']['clean']&hit['target']['target']
    def count(k):return int(np.count_nonzero(k))
    assert count(same)==(98 if o['stage']=='dev' else 118)
    out=dict(eligible=count(ok),left=len(set(rows[ok,0])),shared=count(ok&same),
         both=count(ok&hit['both']['target']),masks={})
    for m in o['masks']:
        h=hit[f'high{m}']['high']
        l=hit[f'low{m}']['low']
        a=(ids[f'high{m}'][:,:2]==y['high'][:,:2]).all(1)
        b=(ids[f'low{m}'][:,:2]==y['low'][:,:2]).all(1)
        out['masks'][str(m)]=dict(high=count(ok&h),low=count(ok&l),joint=count(ok&h&l),
            shared=count(ok&h&l&same),raw=count(h&l),two=count(ok&a&b),
            high_both=count(ok&h&hit['both']['target']),low_both=count(ok&l&hit['both']['target']),
            errors={label:{k:count(v&ok) for k,v in hit[label+str(m)].items()}for label in ['high','low']})
    return out

def choose(dev):
    assert dev['masks']==list(range(16))
    s=scores(dev)
    def rank(i):
        a=s['masks'][str(i)]
        return a['joint'],a['high']+a['low']
    return max(dev['masks'],key=rank)

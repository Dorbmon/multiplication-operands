"""Reconstruct an independent digit interface and a live causal intervention."""
import numpy as np
from scoring import load
from fixed_plan import grid,BACKGROUNDS,SITES
from tap_plan import natural,choices,modes,foil,channel_plan

def verify(q,key,meta):
    assert q['meta']==meta and q['rows']==grid() and SITES[key]==q['sites']
    start=0
    for i,label in enumerate(meta['layers'][:max(SITES[key])]):
        if label=='linear_attention':
            lo,hi=q['offsets'][str(i)]
            assert lo==start and hi>lo
            start=hi
    assert start==len(q['energy'])
    energy=np.asarray(q['energy'])
    groups=channel_plan(q['energy'])
    assert q['sets']=={k:v.tolist()for k,v in groups.items()}
    assert set(groups['top']).isdisjoint(groups['rest']) and len(groups['top'])+len(groups['rest'])==len(energy)
    mass=energy/energy.sum()
    assert mass[groups['top']].sum()>=.95 and mass[groups['top'][:-1]].sum()<.95
    return dict(width=len(energy),amounts={k:dict(n=len(ix),energy=float(mass[ix].sum())) for k,ix in groups.items()},
        by_block={k:dict(energy=float(mass[lo:hi].sum()),kept=int(((lo<=groups['top'])&(groups['top']<hi)).sum()))
            for k,(lo,hi)in q['offsets'].items()})

def arrays(q):
    ids={k:np.asarray(v)for k,v in q['ids'].items()}
    assert all(v.shape==(539,4) for v in ids.values())
    n,b=np.array(q['rows']).T
    other=np.asarray([10*foil(v//10)+v%10 for v in n])
    assert np.all(n!=other) and np.all(n%10==other%10)
    assert all(x!=y for x,y in zip(n*b,other*b))
    def hits(p):
        d=q['meta']['digits']
        nl=q['meta']['nl']
        target=[[d[int(x)]for x in str(v)]+nl for v in p]
        return {k:np.asarray([t[:len(label)].tolist()==label for t,label in zip(v,target)])for k,v in ids.items()}
    return ids,hits(n*b),hits(other*b),n

def tally(x):return int(np.sum(x))

def compare(x,y,mask,n):
    both=x&y&mask
    d=x.astype(int)-y.astype(int)
    stats={str(i):dict(difference=int(d[mask&(n//10==i)].sum()),n=tally(mask&(n//10==i))) for i in np.unique(n//10)}
    return dict(gain=tally(x&~y&mask),loss=tally(y&~x&mask),both=tally(both),tens=stats)

def measure(key,r,partial,exists):
    out={}
    if not partial or exists('tap'):
        fixed=load(key+'_tap')
        out['coordinates']=verify(fixed,key,r['meta'])
        ids,correct,foil_hit,n=arrays(fixed)
        assert set(ids)=={bg+'_'+k for bg in BACKGROUNDS for k in modes()}
        table=out['fixed']=dict(arms={},both={},paired={})
        for name in BACKGROUNDS:
            h=name+'_'
            assert np.array_equal(ids[h+'sham'],ids[h+'null'])
            assert np.all(ids[h+'null']==ids[h+'null'][:1])
            for k in modes():
                key1=h+k
                table['arms'][key1]=dict(correct=tally(correct[key1]),wrong=tally(foil_hit[key1]),
                           retained=tally(correct[key1]&correct[h+'realU']))
            for a,b in [('full','realU'),('full','unchanged'),('lagT','pair'),('top','rest')]:
                table['paired'][h+a+'-'+b]=compare(correct[h+a],correct[h+b],n>0,n)
        for tag in modes():
            table['both'][tag]=tally(correct['small_'+tag]&correct['large_'+tag])
    if not partial or exists('tap_natural'):
        live=load(key+'_tap_natural')
        v=verify(live,key,r['meta'])
        assert v==out['coordinates']
        ids,orig,hits,n=arrays(live)
        assert set(ids)==set(natural())
        assert np.array_equal(ids['base'],ids['sham'])
        ok=orig['base']&hits['target']
        table=out['natural']=dict(n=tally(ok),arms={},paired={})
        for k in natural():
            table['arms'][k]=dict(hit=tally(hits[k]&ok),base=tally(orig[k]&ok),raw=tally(hits[k]),
                           raw_base=tally(orig[k]),retained=tally(hits['full']&hits[k]&ok))
        for a,b in [('full','U'),('full','stop'),('through','stop'),('full','through'),('full','early'),('top','rest')]:
            table['paired'][a+'-'+b]=compare(hits[a],hits[b],ok,n)
    return out

def save(data,table,labels):
    rows=[]
    live=[]
    sets=[]
    for key,r in data.items():
        if 'tap' not in r or 'fixed' not in r['tap']:continue
        v=r['tap']
        c=v['coordinates']
        a=c['amounts']
        sets.append([labels[key],c['width'],*[v for h in ['top001','top01','top05','top'] for v in [a[h]['n'],f"{a[h]['energy']:.3f}"]]])
        d=v['fixed']
        for bg,t in BACKGROUNDS.items():
            def score(k,metric='correct'):return d['arms'][bg+'_'+k][metric]
            rows.append([labels[key],r'$%d\times%d$'%t,*[score(k)for k in ['pair','realU','lagT','unchanged','full']],
               d['both']['full'],score('wrong'),score('wrong','wrong'),*[score(k)for k in choices()[2:7]],
               max(score('random'+str(i))for i in range(3))])
        if 'natural'not in v:continue
        x=v['natural']
        def y(k):return x['arms'][k]['hit']
        live.append([labels[key],x['n'],*[y(k)for k in ['T','U','TU','full','withT','qk','early','middle','late','stop','through']],
             x['arms']['reverse']['base'],y('top'),y('rest'),max(y('random'+str(i))for i in range(3))])
    table('series_tap',rows)
    table('series_tap_live',live)
    table('series_tap_sets',sets)

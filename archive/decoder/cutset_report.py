"""Recover the 1,344-input restrictions and compare numerical and token agreement."""
import gzip
import json
import sys

import numpy as np

from settings import HERE,ROOT,snapshot,test,development
from cutset import PROMPTS,ROLES,REDUCTIONS,SMALL,plans,solve,mask
from chain_report import parse,same,score,count,seq,label,GOALS
from upper_cpu import REV,DIGEST


def write(k,lines):
    (ROOT/'tables'/f'cutset_{k}.tex').write_text(
        ''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in lines))


def verify(src,tag):
    m=src['meta']
    assert (m['revision'],m['sha256'],m['tag'])==(REV,DIGEST,tag)
    assert m['prefix']==PROMPTS['original' if tag=='dev' else tag]
    for key in ('right','mean','source'):assert len(m[key])==64 and int(m[key],16)


def alternative(cost,allowed,limit=32):
    """Best and second distinct assignments, including ties. Retain both per size."""
    assert cost.shape==allowed.shape==(24,14,16)
    dp=np.full((2,limit+1),np.inf)
    dp[0,0]=0.
    for row,keep in zip(cost.reshape(-1,16),allowed.reshape(-1,16),strict=True):
        trial=np.full((16,2,limit+1),np.inf)
        for i in np.flatnonzero(keep).tolist():
            step=i.bit_count()
            trial[i,:,step:]=dp[:,:limit+1-step]+row[i]
        dp=np.partition(trial.reshape(32,-1),1,axis=0)[:2]
        dp.sort(axis=0)
    return dp


def sensitivity(dev):
    """Check whether concentration in block 16 depends on a near tie."""
    allcost=np.array(dev['cost'])
    z,h,m=np.indices((24,14,16))
    outside=(z!=16)|(m==0)
    inside=(z==16)|(m==0)
    a7=(z==16)&(h==7)&(m>=8)
    a8=(z==16)&(h==8)&(m>=8)
    labels={'all':z>=0,'outside':outside,'inside':inside,'no7':~a7,'no8':~a8}
    output=[]
    summary={}
    for t,cost in enumerate([allcost.sum(0),*allcost]):
        plans_={k:alternative(cost,x) for k,x in labels.items()}
        best,second=plans_['all']
        if not t:np.testing.assert_array_equal(best,dev['opt'][:33])
        assert np.isfinite(best).all() and np.isfinite(second[1:]).all()
        assert all(np.all(arr[0]>=best) for arr in plans_.values())
        name=str(t) if t else 'All'
        summary[name]={}
        for j in [1,2,3,4,8,16,32]:
            vals=np.array([best[j],second[j],*[p[0,j] for k,p in plans_.items() if k!='all']])
            row=(100*(1-vals/best[0])).tolist()
            output.append([name,j,*[f'{v:.4f}' for v in row]])
            summary[name][j]=row
    write('sensitivity',output)
    return summary


def costs():
    d=snapshot('cutset_dev')
    verify(d,'dev')
    assert d['rows']==development()
    y=parse(d['all'],261)
    assert np.shape(d['checks'])==(4,24) and (np.array(d['checks'])==261).all()
    assert 0<=d['worst']<1e-6
    errors=np.asarray(d['cost'])
    assert errors.shape==(4,24,14,16) and np.min(errors)==0 and np.all(errors[:,:,:,-1]==0)
    opt,budgets,choices=solve(errors.sum(0))
    assert d['choices']==choices and d['budgets']==budgets and (opt==d['opt']).all()
    # An independent count-only dynamic program uses just the cheapest choice
    # in each head at each local cost. This also checks the saved path costs.
    z=np.array([0.])
    cardinality=np.array([j.bit_count() for j in range(16)])
    for head in errors.sum(0).reshape(336,16):
        z=np.min([np.pad(z+head[cardinality==j].min(),(j,4-j),constant_values=np.inf)
                  for j in range(5)],0)
    assert np.array_equal(z,opt)
    for name,b in budgets.items():
        assert count(mask(choices[name]))==b
        if name in REDUCTIONS:
            cutoff=(1-REDUCTIONS[name])*z[0]
            assert z[b]<=cutoff<z[:b].min()
    print('dev',d['worst'],budgets,'exact',count(same(y,[label(n*b) for n,b in d['rows']])))
    return d,plans(choices)


def paired():
    n=np.asarray(test())[:,0]
    left,idx=np.unique(n,return_inverse=True)
    idx=idx.reshape(-1)
    draws=np.random.default_rng(112079).integers(len(left),size=(10000,len(left)))
    den=np.bincount(idx)[draws].sum(1)
    def estimate(a,b):
        delta=a.astype(int)-b
        means=np.bincount(idx,weights=delta)[draws].sum(1)/den
        return [count(delta>0),count(delta<0),float(100*delta.mean()),
                *np.quantile(100*means,[.025,.975]).tolist()]
    return estimate


def names(k):
    if k=='all':return 'All'
    if k=='native':return 'Ordinary'
    if k=='constant':return 'None'
    if k.startswith('rest_'):return 'Rest '+names(k[5:])
    if k.startswith('b'):return k[1:]+' reads'
    if k.startswith('p'):return f"{100*REDUCTIONS[k]:g}"+r'\%'
    raise KeyError(k)


def verify_test(tag,dev,opts):
    src=snapshot('cutset_'+tag)
    verify(src,tag)
    if tag=='original':
        for k in ('right','mean'):assert src['meta'][k]==dev['meta'][k]
    assert src['choices']==dev['choices'] and src['rows']==test()
    assert list(src['results'])==list(opts)
    ys={'native':parse(src['native'])}
    copies={}
    for k,r in src['results'].items():
        y=ys[k]=parse(r)
        key=opts[k].tobytes()
        if key in copies:assert r==copies[key]
        copies[key]=r
    assert len(set(ys['constant']))==1
    # The float32 GPU comparison is a separate implementation and only
    # needed for the unedited questions. Keep all disagreements visible.
    with gzip.open(ROOT/'circuit'/'data'/f'partition_{tag}.json.gz') as f:raw=json.load(f)
    assert raw['rows']==test() and raw['prefix']==PROMPTS[tag]
    ids=[w for p in raw['parts'] for w in p['native']['ids']]
    diff=count(np.any(np.array(ids)!=np.asarray(src['native']['ids']),axis=1))
    parsed=count(~same(ys['native'],list(map(seq,ids))))
    return ys,[len(copies),diff,parsed]


def fmt(x):return f'{round(x,1) or 0.:.1f}'


def main(partial=False):
    dev,opts=costs()
    sizes,byblock,compare,paired_rows,abl,checks=[],[],[],[],[],[]
    scores={}
    results={'selected':{},'runs':{},'paired':{},'intersection':{},'sensitivity':sensitivity(dev)}
    regular=['all','constant',*dev['choices'],'rest_p99000','rest_p99900']
    errors=np.asarray(dev['cost']).sum(0)
    for k in regular:
        use=opts[k]
        cost=sum(errors[z,h,sum(int(bit)<<i for i,bit in enumerate(use[z,h]))]
                 for z in range(24) for h in range(14))
        stats=[count(use),*[count(use[...,j]) for j in range(4)],
               count(use[:16]),count(use[16]),count(use[17:])]
        sizes.append([names(k),*stats,f'{100*cost/dev["opt"][0]:.5f}'])
        results['selected'][k]=dict(counts=stats,cost=float(cost),
                          edges=[[int(z),int(h),ROLES[p]] for z,h,p in np.argwhere(use)])
    for z in range(24):
        byblock.append([z,*[count(opts[k][z,:,j]) for k in ('p95000','p99000','p99900') for j in range(4)]])
    write('sizes',sizes)
    write('blocks',byblock)
    estimate=paired()
    for tag in PROMPTS:
        if partial and not (HERE/'data'/f'cutset_{tag}.json.gz').exists():continue
        ys,check=verify_test(tag,dev,opts)
        checks.append([tag.capitalize(),*check])
        print(tag,check)
        results['runs'][tag]=r={k:score(y,ys['native']) for k,y in ys.items()}
        s=scores[tag]={k:same(y,GOALS) for k,y in ys.items()}
        results['paired'][tag]=p={}
        prefix=tag[0].upper()
        for k in ('native',*regular):
            v=r[k]
            values=[names(k),v['first'],v['exact']-v['three'],v['three'],v['exact'],v['same'],v['errors']]
            if k!='all':
                p[k]=estimate(s[k],s['all'])
                paired_rows.append([prefix,names(k),*p[k][:2],*map(fmt,p[k][2:])])
            compare.append([prefix,*values])
            print(*values)
        for k in ('all','p99900'):
            for trial in opts:
                if not trial.startswith(k+'_'):continue
                vals=p[trial]=estimate(s[trial],s[k])
                abl.append([prefix,names(k),trial[len(k)+1:],count(opts[trial]),count(s[k]),
                            count(s[trial]),*vals[:2],*map(fmt,vals[2:])])
    if len(scores)==2:
        for k in scores['original']:
            results['intersection'][k]=count(scores['original'][k]&scores['new'][k])
        for row,k in zip(compare,['native',*regular]*2,strict=True):
            row.append(results['intersection'][k])
        write('scores',compare)
        write('paired',paired_rows)
        write('ablate',abl)
        write('checks',checks)
        print('both',results['intersection'])
    (HERE/'cutset_results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main('--partial' in sys.argv)

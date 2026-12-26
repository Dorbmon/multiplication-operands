"""Recover attention weights and all four-factor counterfactuals on CPU."""
import json,gzip
from pathlib import Path
import numpy as np
from plan import PREFIX,OPS,PAIRS,NAMES,grid,gains
ROOT=Path(__file__).resolve().parent

def load(name):return json.load(gzip.open(ROOT/'data'/(name+'.json.gz')))
def table(name,rows):
    path=ROOT.parent/'tables'/f'route_{name}.tex'
    path.write_text(''.join(' & '.join(map(str,r))+r' \\'+'\n'for r in rows))
def char(i):return [r'$\times$','$+$','$-$'][i]

def scores(d):
    z=np.asarray(d['logits'])
    assert z.shape==(len(d['cases']),3,2,4,4) and np.isfinite(z).all()
    assert np.array_equal(z[:,:,:,::2,0],z[:,:,:,1::2,0])
    arrays=[]
    for mask in range(16):
        q=2*(mask&1)
        log=z[:,:,:,q].copy()
        for i in (1,2,3):
            if mask&(1<<i):log[...,i]=z[:,:,:,q+1,i]
        a=np.exp(log-log.max(-1,keepdims=True))
        arrays.append(a[...,2]/a.sum(-1))
    return np.stack(arrays,-1)

def measurements(a):
    x,y=a[:,0],a[:,-1]
    d=np.abs(y-x)
    error=((np.abs(a-y[:,None])+np.abs(a[:,::-1]-x[:,None]))/2).sum(0)/d.sum()
    assert np.isclose(error[0],1.) and error[15]==0
    totals=gains(a).mean(0)
    return dict(base=float(x.mean()),target=float(y.mean()),effects=totals.tolist(),means=a.mean(0).tolist(),
             abs_change=float(d.mean()),error=error.tolist())
def query():
    o=load('query')
    assert o['pairs']==list(map(list,PAIRS))and o['prefix']==PREFIX
    out={}
    raw={}
    rows=[]
    for tag in ['dev','test']:
        assert o[tag]['cases']==grid(tag)
        d=scores(o[tag])
        assert np.array_equal(d[:,0,:,0],d[:,1,:,0])and np.array_equal(d[:,1,:,-1],d[:,2,:,-1])
        assert np.array_equal(d[:,0,:,-1],d[:,2,:,0])
        info=out[tag]={}
        for k,(i,j)in enumerate(PAIRS):
            for h in [0,1]:
                data=measurements(d[:,k,h])
                name=OPS[i]+OPS[j]+'_'+str(h+7)
                info[name]=data
                if tag=='test':
                    best=np.argmin([out['dev'][name]['error'][2**m]for m in range(4)])
                    rows.append([char(i),char(j),h+7,*[f'{x:.3f}' for x in [data['base'],data['target'],*data['effects']]],
                         NAMES[best].capitalize(),f"{data['error'][2**best]:.3f}",f"{data['error'][15-2**best]:.3f}"])
        raw[tag]=d
    table('query',rows)
    return out
def compare(o,label,ref,arms):
    from plan import directed,performance
    assert o['meta']==ref['meta']and o['directions']==[list(g)for g in directed()]
    assert o['plan']==json.loads(json.dumps(arms))
    cases=grid(label)
    d=o[label]
    assert d['cases']==cases
    weights=np.asarray(d['weights'])
    names=['base','target']+list(arms)
    assert weights.shape==(len(cases),4,len(names),2)
    assert np.isfinite(weights).all() and (weights>=0).all() and (weights<=1).all()
    assert np.array_equal(weights[:,:,0],weights[:,:,names.index('null')])
    assert np.array_equal(weights[:,:,1],weights[:,:,names.index('all')])
    assert np.array_equal(weights[:,::2,0],weights[:,1::2,1])
    assert np.array_equal(weights[:,::2,1],weights[:,1::2,0])
    direct=scores(ref[label])
    extra=weights[:,::2,:2].transpose(0,1,3,2)-direct[:,:2,:,[0,-1]]
    excess=np.abs(extra)
    error=performance(weights)
    return dict(error={k:y.tolist()for k,y in zip(names,error.T)},mean_discrepancy=float(excess.mean()),
                max_discrepancy=float(excess.max()))
def trace():
    from plan import selection,scan
    o=load('trace')
    ref=load('query')
    out={label:compare(o,label,ref,scan())for label in ['dev','test']}
    out['selected']=[selection(o,i) for i in range(2)]
    stats=out['test']['error']
    fields=['M0','A0','keepR','keepE']
    table('sources',[[i,*[f"{stats[tag][h]:.3f}"for h in [0,1]for tag in ['one'+str(i),'omit'+str(i),'before'+str(i+1)if i<16 else 'all']]] for i in range(17)])
    return out


def relay_analysis():
    from plan import relay,selection
    o=load('relay')
    ref=load('query')
    j=selection(load('trace'))
    assert o['selection']==j
    out={tag:compare(o,tag,ref,relay(j))for tag in ['dev','test']}
    def order(prefix,h,n=16):
        x=out['dev']['error']
        return min(range(n),key=lambda i:x[prefix+str(i)][h])
    rows=[]
    for prefix,n in [('start',17),('persist',17),('attention',16),('mlp',16),('state',16),('oneH',14)]:
        out[prefix]=[order(prefix,h,n)for h in range(2)]
    for i in range(17):
        r=out['test']['error']
        rows.append([i,*[f"{r[tag+str(i)][h]:.3f}" if tag+str(i) in r else '--'
                            for h in range(2) for tag in ['start','persist','attention','mlp','state']]])
    table('relay',rows)
    t=trace()['test']['error']
    joint=[]
    for i,row in enumerate(rows):
        early=[f"{t[tag][h]:.3f}" for h in [0,1] for tag in ['one'+str(i),'omit'+str(i),'before'+str(i+1) if i<16 else 'all']]
        joint.append([i,*early,row[1],row[2],row[6],row[7]])
    table('blocks',joint)
    return out


def head_analysis():
    from plan import headrows,pivot
    o=load('head')
    earlier=load('relay')
    ref=load('query')
    j=pivot(earlier)
    assert o['selection']==j
    names=['base','target']+list(o['plan'])
    results={}
    for tag in ['dev','test']:
        x=results[tag]=compare(o,tag,ref,headrows())
        w=np.asarray(o[tag]['weights'])
        v=np.asarray(earlier[tag]['weights'])
        before=['base','target']+list(earlier['plan'])
        x['discrepancies']={}
        for key,level in [('prior',j+1),('both',j)]:
            e=np.abs(w[:,:,names.index(key)]-v[:,:,before.index('persist'+str(level))])
            x['discrepancies'][key]=dict(mean=float(e.mean()),max=float(e.max()))
        prior=w[:,:,names.index('prior')]
        goal=w[:,:,names.index('both')]
        diff=np.abs(prior-goal).sum((0,1))
        x['change']=(diff/(len(w)*4)).tolist()
        errors=np.abs(w-goal[:,:,None]).sum((0,1))/diff
        x['conditional']={k:r.tolist()for k,r in zip(names,errors)}
    run=results['dev']['conditional']
    results['heads']=[int(min(range(14),key=lambda k:run['both'+str(k)][i]))for i in [0,1]]
    rows=[]
    x=results['test']['conditional']
    for j in range(14):
        rows.append([j,*[f"{x[name+str(j)][i]:.3f}"for i in [0,1]for name in ['both','keys','values','omit']]])
    table('heads',rows)
    return results

if __name__=='__main__':
    summary=dict(query=query())
    if (ROOT/'data/trace.json.gz').exists():summary['trace']=trace()
    if (ROOT/'data/relay.json.gz').exists():summary['relay']=relay_analysis()
    if (ROOT/'data/head.json.gz').exists():summary['head']=head_analysis()
    if (ROOT/"data/switch.json.gz").exists():
        import switch_report
        summary["switch"]=switch_report.evaluate(summary,load,table)
    if (ROOT/"data/cross.json.gz").exists():
        import cross_report
        summary["cross"]=cross_report.measure(summary,load,table)
    (ROOT/'results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


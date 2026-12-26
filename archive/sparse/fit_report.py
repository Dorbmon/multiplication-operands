"""Compare binary selection methods with their common initialization."""
import json
import numpy as np
from sparsity import ROOT,DATA,WIDTH,BLOCKS,PROMPTS,TAGS,load,statistics,rows,score
from fit_plan import SEEDS,BUDGETS,STEPS,RATE,BATCH,name,masks,choose,tests

def count(q):return int(np.count_nonzero(q))
def verify(trial,method,rank,bank):
    assert trial['meta']==rank['meta'] and trial['rows']==rank['rows']
    assert trial['seeds']==list(SEEDS)and trial['budgets']==list(BUDGETS)
    assert set(trial['masks'])=={name(k,s)for k in BUDGETS for s in SEEDS}
    if method=='fit':
        assert trial['bs']==BATCH and trial['steps']==STEPS and trial['rate']==RATE
    else:
        assert trial['steps']==24 and trial['bs']==64 and trial['n']==256
        for s in SEEDS:
            idx=np.random.default_rng(s).choice(len(trial['rows']),size=256,replace=False)
            assert trial['sample'][str(s)]==idx.tolist()
            x,y=np.array(trial['checks'][str(s)]).T
            assert len(x)==4 and np.allclose(x,y,atol=.0015,rtol=.02)
    details={}
    for k in BUDGETS:
        i=np.flatnonzero(bank['baseline'+str(k)]).tolist()
        for seed in SEEDS:
            a=name(k,seed)
            p=trial['masks'][a]
            assert p['initial']==i
            loss=np.asarray(p['loss'])
            assert np.isfinite(loss).all() and loss.min()>=0
            if method=='swap':
                assert len(loss)==25 and np.all(np.diff(loss)<=0)
                assert len(p['steps'])==24
                for val,after,proposed in zip(loss[:-1],loss[1:],p['steps']):
                    assert after==min([val]+[q for size,q in proposed])
                    assert all(0<size<=k//4 for size,q in proposed)
                    assert all(q>=val for size,q in proposed[:-1])
                start,last=float(loss[0]),float(loss[-1])
            else:
                assert len(loss)==STEPS
                start,last=float(loss[:10].mean()),float(loss[-10:].mean())
            z=bank[a]
            details[a]=dict(start=start,last=last,retained=len(set(i)&set(p['indices'])),
               layers=z.sum(1).tolist(),first=z[6,3533].item(),early=z[5,97].item(),middle=z[4,3912].item())
    return details

def validate(t,tag,bank,sel,reference):
    assert t['meta']==reference['meta'] and t['bs']==reference['bs']==240
    assert t['tag']==tag and t['prefix']==reference['prefix']==PROMPTS[int(tag=='alternate')]
    assert t['rows']==reference['rows']==list(map(list,rows('dev'if tag=='dev'else 'test')))
    y=t['ids']
    assert set(y)==set(bank)|{'full','clean','target'}
    for key in ['clean','target','full']:assert y[key]==reference['ids'][key]
    if tag=='dev':assert choose(y)==t['selection']==sel
    else:assert t['selection']==sel
    for k in BUDGETS:
        z=('global'if tag=='dev'else 'level')+str(k//8)
        # The separate test set uses the allocation chosen in the
        # attribution study. It coincides here with the global allocation.
        if tag=='dev' or reference['selection']['winner']['global_order']:
            assert reference['ids'][z]==y['baseline'+str(k)]
    for key,v in y.items():
        a=np.asarray(v)
        assert a.shape==(len(t['rows']),4)and a.dtype.kind=='i'and a.min()>=0
    return y

def summarize(t,bank,sel):
    ps=t['rows']
    n,b,d=np.array(ps).T
    z=t['ids']
    ok,hits,_=score(z,ps)
    budget=sel['chosen']
    sets={'all':n>=0,'33':(n*b>=100)&(n*d>=100)}
    if t['tag']!='dev':
        for i,j in [(2,2),(2,3),(3,2)]:sets[str(i)+str(j)]=((n*b>=100)==(i==3))&((n*d>=100)==(j==3))
    out={}
    for label,active in sets.items():
        keep=ok&active
        ns,ix=np.unique(n[keep],return_inverse=True)
        sizes=np.bincount(ix)
        data=out[label]=dict(n=count(keep),N=count(active),left=len(ns),arms={},comparisons={})
        a=data['arms']
        for key,q in hits.items():
            a[key]=dict(exact=count(q&keep),raw=count(q&active),kept=count(q&keep&hits['full']),
                       lost=count(~q&keep&hits['full']),gain=count(q&keep&~hits['full']))
        for k in BUDGETS:
            first,second=(name(k,r)for r in SEEDS)
            decisions=hits[first]&hits[second]
            effect=[(s,'baseline'+str(k))for s in [first,second]]+[(first,second)]
            data.setdefault('common',{})[k]=dict(both=count(decisions&keep),subset=count(bank[first]&bank[second]))
            for u,v in effect:
                delta=hits[u].astype(int)-hits[v].astype(int)
                diff=delta[keep]
                group=np.bincount(ix,weights=diff)
                info=data['comparisons'][u+'-'+v]=dict(gain=count(diff>0),loss=count(diff<0),
                     positive=count(group>0),negative=count(group<0))
                if k==budget:
                    weights=np.random.default_rng(9331).multinomial(len(ns),np.ones(len(ns))/len(ns),10000)
                    info['interval']=np.quantile((weights@group)/(weights@sizes),[.025,.975]).tolist()
    return out

def evaluate(method,rank,partial):
    if partial and not (DATA/(method+'.json.gz')).exists():return {}
    r=load(method)
    bank=masks(r['masks'],statistics(rank['parts'])['integral'])
    out=dict(training=verify(r,method,rank,bank))
    if partial and not (DATA/(method+'_dev.json.gz')).exists():return out
    dev=load(method+'_dev')
    sel=choose(dev['ids'])
    out['choice']=sel
    validate(dev,'dev',bank,sel,load('dev'))
    out['dev']=summarize(dev,bank,sel)
    extended=tests(bank,sel['chosen'])
    results=out['test']={}
    for tag in TAGS:
        if partial and any(not (DATA/(k+'.json.gz')).exists()for k in (method+'_'+tag,tag)):continue
        t=load(method+'_'+tag)
        validate(t,tag,extended,sel,load(tag))
        results[tag]=summarize(t,extended,sel)
    return out

def generate(fits,table):
    progress=[]
    for method,o in fits.items():
        if 'training'not in o:continue
        for k in BUDGETS:
            row=[('Scores'if method=='fit'else 'Swaps'),k]
            for s in SEEDS:
                f=o['training'][name(k,s)]
                row.extend([f"{f['start']:.3f}",f"{f['last']:.3f}",f['retained']])
            if 'choice' in o:
                dev=o['dev']['33']
                row.append(dev['common'][k]['subset'])
                for key in ['baseline'+str(k)]+[name(k,s)for s in SEEDS]:
                    row.extend([dev['arms'][key]['exact'],dev['arms'][key]['kept']])
            progress.append(row)
    table('train',progress)
    for method,o in fits.items():
        if 'test'not in o:continue
        sel=o['choice']['chosen']
        ps=o['test']
        names={'full':'Dense'}
        for k in BUDGETS:
            names['baseline'+str(k)]=f'{k} initial'
            for j,s in enumerate(SEEDS):names[name(k,s)]=str(k)+' '+('A'if j==0 else 'B')
        names.update(shared='Intersection',union='Union',only0='Only A',only1='Only B',complement0='Outside A',complement1='Outside B')
        for i in range(1,len(BLOCKS)):
            names['front'+str(i)]=f'A to B at {i+16}'
            names['back'+str(i)]=f'B to A at {i+16}'
        for j,label in enumerate(['A','B']):
            for m in BLOCKS:names[f'omit{j}_{m}']=label+' omit M'+str(m)
            for m in (22,21,20):names[f'cell{j}_{m}']=label+' omit unit '+str({22:3533,21:97,20:3912}[m])
        rows_out=[]
        for key,text in names.items():
            row=[text]
            for sub in ps.values():
                for family in ('33','all'):
                    q=sub[family]['arms'][key]
                    row.extend([q['exact'],q['kept'],q['raw']])
            rows_out.append(row)
        table('details_'+method,rows_out[:24])
        table('patch_'+method,rows_out[24:])

def main(partial=False):
    from measure import table
    rank=load('rank')
    fits={m:evaluate(m,rank,partial)for m in ('fit','swap')}
    generate(fits,table)
    for method,o in fits.items():
        if 'choice'in o:print(method,o['choice'])
    (ROOT/'fits.json').write_text(json.dumps(fits,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    import sys
    main('--partial'in sys.argv)

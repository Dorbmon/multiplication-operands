"""Cross-operation selectivity, the two factors in the read and paired controls."""
import json
import sys
import numpy as np

from measure import table,count
from scheme import ROOT,MODELS,load
from role_plan import KEYS,OPS,PREFIX,M,P,FOUR,assignments,panel,fact

SHORT={'g41':'4.1','g42':'4.2'}
SYMBOL={'mul':r'$\times$','add':r'$+$','sub':r'$-$'}


def intervals(n):
    left,idx=np.unique(n,return_inverse=True)
    resample=np.random.default_rng(418235).integers(len(left),size=(10000,len(left)))
    den=np.bincount(idx)[resample].sum(1)
    def effect(delta):
        scores=np.bincount(idx,weights=delta)[resample].sum(1)/den
        return dict(difference=float(delta.mean()),ci=np.quantile(scores,[.025,.975]).tolist(),
                    gains=count(delta>0),losses=count(delta<0))
    return effect


def check(key):
    raw=load(key,'roles')
    m=raw['meta']
    assert raw['key']==key and (m['name'],m['revision'])==MODELS[key][:2]
    assert m['dtype']=='float32' and not m['tf32'] and m['attention']=='math' and m['prefix']==PREFIX
    assert m['numbers'][90:]==m['answers'] and m['nl']==[198]
    code=np.asarray(m['numbers'])[:,0]
    assert len(code)==len(set(code))==990
    assert raw['rows']==panel() and tuple(raw['ops'])==OPS
    plan=assignments()
    assert raw['plan']=={k:list(v) for k,v in plan.items()} and list(raw['plan'])==list(plan)
    x=raw['parts']
    def field(k):return np.concatenate([p[k] for p in x])
    n,b,d=np.asarray(raw['rows']).T
    assert len(n)==946 and np.all(n[::2]==n[1::2]) and np.all(b[::2]==d[1::2])
    assert [len(p['ids']) for p in x]==[min(raw['bs'],946-i) for i in range(0,946,raw['bs'])]
    ordinary,ids,margin,labels,alpha,norms,cos=(field(k) for k in ('ordinary','ids','margin','labels','alpha','magnitude','cos'))
    assert ordinary.shape==(946,3,2,2) and ids.shape==(946,3,len(plan),2)
    assert margin.shape==ids.shape[:-1] and labels.shape==(946,3,2)
    assert alpha.shape==(946,3,40) and norms.shape==(946,3,8) and cos.shape==(946,8,3,3)
    assert all(np.isfinite(t).all() for t in (margin,alpha,norms,cos))
    assert np.all((alpha>=0)&(alpha<=1)) and (norms>0).all()
    assert np.max(np.abs(cos))<1.00001 and np.allclose(cos.diagonal(axis1=2,axis2=3),1.,atol=.00001)
    for y in (ids,ordinary):assert np.issubdtype(y.dtype,np.integer) and (y>=0).all() and (y<100352).all()
    answers=np.asarray([[[fact(t,a,c)[1] for c in (i,j)] for t in OPS] for a,i,j in raw['rows']])
    assert np.array_equal(code[answers-10],labels)
    targets=np.stack([labels,np.full_like(labels,198)],-1)
    ok=(ordinary==targets).all((2,3))
    shared=ok.all(1)
    assert shared.any()
    hits=(ids==targets[:,:,1:2]).all(-1)
    number=ids[:,:,:,0]==targets[:,:,1:2,0]
    held=(ids==targets[:,:,0:1]).all(-1)
    assert np.all(~hits|number) and not np.any(held&hits)
    recon={k:max(r[k] for r in x) for k in ('rebuild','worst')}
    assert max(recon.values())<.001
    idx=list(plan).index
    for k in ('base','sham'):
        recon[k]=count((ids[:,:,idx(k)]!=ordinary[:,:,0]).any(-1))
    for k in ('all','M','P'):
        recon[k]=count((ids[:,:,idx(k)]!=ids[:,:,idx('native_'+k)]).any(-1))
    status=dict(size=len(n),common=count(shared),left=len(set(n[shared])),checks=recon,results={},comparisons={})
    effect=intervals(n[shared])
    for j,t in enumerate(OPS):
        result=status['results'][t]=dict(eligible=count(ok[:,j]),arms={})
        def h(k):return hits[shared,j,idx(k)]
        for i,k in enumerate(plan):
            y=hits[:,j,i]
            result['arms'][k]=dict(common=count(y&shared),raw=count(y),eligible=count(y&ok[:,j]),
                 numeral=count(number[:,j,i]&shared),original=count(held[:,j,i]&shared),
                 margin=float(margin[shared,j,i].mean()))
        # Same-context read, factorized read, and literal source must agree
        # up to possible batch-dependent rounding. Count rather than discard.
        for u in ('all','M','P'):
            for q in (f'{u}_{t}_{t}',f'literal_{u}_{t}',f'same_{u}_{t}'):
                ref=idx('base' if q.startswith('same_') else u)
                recon[q]=count((ids[:,j,idx(q)]!=ids[:,j,ref]).any(1))
        result['probability']=alpha[shared,j].mean(0).tolist()
        result['magnitude']=norms[shared,j].mean(0).tolist()
        result['cosine']=cos[shared,:,j].mean(0).tolist()
        result['replay']={p:effect(h(u).astype(int)-h(v).astype(int)) for p,u,v in [
            ('M-P','M','P'),('noP-noM','noP','noM'),('12-13','12','13'),
            ('equal','common_12','common_13'),('unit','unit_12','unit_13'),
            ('exchanged','exchange_12','exchange_13'),('swapped','pair_swap_M','pair_swap_P')]}
    for j,u in enumerate(OPS[1:],1):
        def diff(i,a,b):return hits[shared,i,idx(a)].astype(int)-hits[shared,i,idx(b)].astype(int)
        status['comparisons'][u]={a:effect(diff(0,a,b)-diff(j,a,b)) for a,b in [
            ('M','P'),('noP','noM'),('12','13'),('common_12','common_13'),('unit_12','unit_13')]}
    return status


def fmt(x):return f"{round(x*100,1) or 0.:.1f}"


def main(partial=False):
    main,geometry,factor,compared,cross,swaps,raw_rows,verify=[],[],[],[],[],[],[],[]
    results={}
    for key in KEYS:
        if partial and not (ROOT/'data'/f'{key}_roles.json.gz').is_file():continue
        r=results[key]=check(key)
        print(key,r['common'],r['left'],{k:v for k,v in r['checks'].items() if v})
        c=r['checks']
        verify.append([SHORT[key],r['common'],r['left'],f"{c['rebuild']*1e6:.0f}",f"{c['worst']*1e6:.0f}",
                       *[c[k] for k in ('base','sham','all','M','P')],
                       sum(v for k,v in c.items() if '_' in k)])
        for op,u in r['results'].items():
            prefix=[SHORT[key],SYMBOL[op]]
            a=u['arms']
            def score(k):return a[k]['common']
            fields=('all','M','P','noM','noP','four','other','1','12','13','20')
            main.append([*prefix,r['common'],*[score(k) for k in fields]])
            raw_rows.append([*prefix,u['eligible'],*[a[k]['raw'] for k in fields]])
            print(op,dict(zip(fields,main[-1][3:])))
            geometry.append([*prefix,*[f"{u['probability'][h]:.3f}" for h in FOUR],
                *[score(k) for j in ('12','13') for k in (j,'exchange_'+j,'common_'+j,'unit_'+j)]])
            for k,z in u['replay'].items():
                compared.append([*prefix,k,z['gains'],z['losses'],fmt(z['difference']),*map(fmt,z['ci'])])
            for task in OPS:
                j=OPS.index(task)
                factor.append([*prefix,SYMBOL[task],*[f"{u['cosine'][h][j]:.3f}" for h in [0,2,4]],
                             *[score(f'{stem}_{v}_{task}') for stem in ('literal','same') for v in ('all','M','P')]])
                cross.append([*prefix,SYMBOL[task],*[score(f'{v}_{task}_{t}') for v in ('all','M','P') for t in OPS]])
        for op,contrasts in r['comparisons'].items():
            for k,z in contrasts.items():
                swaps.append([SHORT[key],SYMBOL[op],k.replace('_',' '),fmt(z['difference']),*map(fmt,z['ci'])])
    for k,body in (('checks',verify),('heads',main),('raw',raw_rows),('geometry',geometry),('literal',factor),
                   ('cross',cross),('paired',compared),('reversal',swaps)):
        table('roles_'+k,body)
    (ROOT/'role_results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main('--partial' in sys.argv)

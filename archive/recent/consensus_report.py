"""Subsets of the selected experts and controls outside the observed routes."""
import itertools
from pathlib import Path
import numpy as np
from consensus_plan import CORE,BITS,ALTERNATIVES,labels,random_order
from groups_plan import RECEIVER
from scoring import load

def count(mask):return int(np.count_nonzero(mask))
def joins(parts,*keys):
    def get(q):
        for k in keys:q=q[k]
        return q
    return np.concatenate([get(p) for p in parts])

def analyze(t,earlier):
    n,b,d,m,q=np.asarray(t['cases']).T
    N=len(n)
    assert t['core']==list(CORE) and t['site']==RECEIVER and t['arms']==labels()
    assert t['cases']==earlier['cases'][:N] and t['meta']==earlier['meta']
    prior=set.intersection(*(set(row)for row in earlier['route']['clean']))
    assert prior==set(CORE)
    assert (n*b//100==m*d//100).all()and (n*d//100==q*b//100).all()
    a,c=n*b//100,n*d//100
    assert (a!=c).all()
    digits=np.asarray(t['meta']['digits'])
    orig,alt=digits[a],digits[c]
    parts=t['parts']
    route=joins(parts,'routes')
    weights=joins(parts,'weight')
    scores=joins(parts,'router')
    assert route.shape==(N,4,8)and weights.shape==(N,8)and scores.shape==(N,256)
    assert np.isfinite(scores).all() and np.isfinite(weights).all()
    assert np.all((route>=0)&(route<256))and np.all(np.diff(np.sort(route,axis=2),axis=2)>0)
    assert np.max(abs(weights.sum(1)-1))<.005 and np.all(np.diff(weights,axis=1)<=0)
    ordered=np.take_along_axis(scores,route[:,0],axis=1)
    assert np.array_equal(ordered,np.sort(scores,axis=1)[:,::-1][:,:8])
    exp=np.exp(ordered-ordered.max(1,keepdims=True))
    assert np.max(np.abs(exp/exp.sum(1,keepdims=True)-weights))<.002
    route0=route[:,0]
    present=np.stack([(route0==i).any(1)for i in CORE],axis=1)
    info=dict(N=N,core=present.sum(0).tolist(),all_core=count(present.all(1)),details={},alternatives={},attribution={})
    info['common_with_initial']={k:count(np.all(np.sort(route[:,i],1)==np.sort(np.asarray(earlier['route'][k])[:N],1),1)) for i,k in enumerate(('clean','target','A','B'))}
    rands=random_order(range(N))
    mask=np.zeros((N,256),dtype=bool)
    row=np.arange(N)
    for group in [0,2,3]:mask[row[:,None],route[:,group]]=True
    for j,k in enumerate(ALTERNATIVES):
        v=joins(parts,'alternatives',k)
        assert v.shape==(N,8) and np.all(np.diff(np.sort(v,axis=1),axis=1)>0)
        assert v.min()>=0 and v.max()<256 and not mask[row[:,None],v].any()
        if j==0:
            assert np.array_equal(np.argsort(np.where(mask,np.inf,-scores),axis=1,kind='stable')[:,:8],v)
        else:
            cand=rands[j-1]
            expected=np.stack([z[~b[z]][:8] for z,b in zip(cand,mask)])
            assert np.array_equal(v,expected)
    keys=['clean','target','A','B',*labels()]
    ids={}
    margins={}
    for k in keys:
        v=joins(parts,'scores',k,0)
        u=joins(parts,'scores',k,1)
        assert v.shape==(N,1)and u.shape==(N,10) and np.isfinite(u).all()
        ids[k]=v[:,0]
        ix=np.isin(v[:,0],digits)
        assert np.array_equal(digits[u[ix].argmax(1)],v[ix,0])
        margins[k]=u[row,c]-u[row,a]
    for k in ['identity','A0','B0','Anorm0','Bnorm0']:
        assert all(p['scores'][k]==p['scores']['clean']for p in parts)
    ok=(ids['clean']==orig)&(ids['target']==alt)&(ids['A']==orig)&(ids['B']==alt)
    ns,ix=np.unique(n[ok],return_inverse=True)
    sizes=np.bincount(ix)
    assert len(ns)>0
    w=np.random.default_rng(620971).multinomial(len(ns),np.ones(len(ns))/len(ns),10000)
    def check(x):
        g=np.bincount(ix,weights=x[ok])
        return dict(mean=float(x[ok].mean()),interval=np.quantile((w@g)/(w@sizes),[.025,.975]).tolist())
    info.update(n=count(ok),clusters=len(ns),load=[float(weights[(route0==i)].sum()/N)for i in CORE])
    def score(k):
        A,B=ids['A'+k],ids['B'+k]
        signed=margins['B'+k]-margins['A'+k]
        pattern=dict(digit=(A==orig)&(B==alt),right=(A==alt)&(B==orig),
                     unchanged=(A==orig)&(B==orig),new=(A==alt)&(B==alt))
        result={p:count(z&ok)for p,z in pattern.items()}
        result.update(first=count(ok&(A==orig)),second=count(ok&(B==alt)),raw=count(pattern['digit']),margin=check(signed))
        return result,pattern['digit'].astype(float),signed
    def effect(k):
        a,b,cos=joins(parts,'effects','B'+k).T
        assert np.all(a>=0)and np.all(b>0)and np.all(np.abs(cos)<1.00001)
        return dict(ratio=float((a/b)[ok].mean()),cos=float(cos[ok].mean()),norm=float(a[ok].mean()))
    hits={}
    margins_by_set={}
    for i in BITS:
        key=str(i)
        obs,hits[i],margins_by_set[i]=score(key)
        norm=score('norm'+key)[0]
        info['details'][key]=dict(actual=obs,matched=norm,**effect(key))
    for key in ALTERNATIVES:
        item=dict(baseline=count((ids['base_'+key]==orig)&ok),**effect('_'+key))
        for name in ('raw','add','adj'):
            obs,taken,_=score(name+'_'+key)
            item[name]=obs
            item[name]['versus_full']=check(taken-hits[15])
        info['alternatives'][key]=item
    for name,game in [('digit',hits),('margin',margins_by_set)]:
        totals=np.zeros((4,N))
        orders=list(itertools.permutations(range(4)))
        for o in orders:
            start=0
            for i in o:
                end=start|(1<<i)
                totals[i]+=game[end]-game[start]
                start=end
        totals/=len(orders)
        assert np.allclose(totals.sum(0),game[15]-game[0])
        info['attribution'][name]=[check(z)for z in totals]
    info['comparisons']={k:check(hits[i]-hits[j])for k,i,j in [
        ('core-other',7,8),('core-full',7,15),('full-other',15,8)]}
    return info

def evaluate(meta,partial=False):
    if partial and not (Path(__file__).parent/'data'/'q4_consensus.json.gz').is_file():return {}
    t=load('q4_consensus')
    assert t['meta']==meta and len(t['cases'])==606
    return analyze(t,load('q4_experts_opposed'))

def save(info,table):
    if not info:return
    a=[]
    for i in BITS:
        z=info['details'][str(i)]
        row=['Y' if i&(1<<j)else '--'for j in range(4)]
        row+=[f"{z[k]:.3f}"if i else '--'for k in ('ratio','cos')]
        for item in ['actual','matched']:
            q=z[item]
            row+=[q['digit'],q['right'],q['unchanged'],f"{q['margin']['mean']:.2f}"]
        a.append(row)
    table('q4_core',a)
    comparisons=[]
    for k in ALTERNATIVES:
        z=info['alternatives'][k]
        row=[k.title(),z['baseline'],f"{z['ratio']:.3f}",f"{z['cos']:.3f}"]
        for task in ('raw','add','adj'):
            q=z[task]
            row+=[q['digit'],q['right'],q['unchanged'],f"{q['margin']['mean']:.2f}"]
        comparisons.append(row)
    table('q4_disjoint',comparisons)
    values=[]
    for j,name in enumerate(['63','86','135','Other five']):
        def mean_ci(field):
            x=info['attribution'][field][j]
            factor=100 if field=='digit'else 1
            return [f"{f*factor:.2f}"for f in [x['mean'],*x['interval']]]
        values.append([name,*mean_ci('digit'),*mean_ci('margin')])
    table('q4_marginals',values)

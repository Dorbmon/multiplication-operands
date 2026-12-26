"""Compare the assignment rules on identical free tests and supplied histories."""
from itertools import combinations
import json

import numpy as np

from channel_fit_plan import STEPS,LR,unpack,key_for
from channel_fit_report import check_meta,contrast
from channel_splits_plan import targets,spec,split,evaluation,folds,grid,training,group,QUESTION
from scoring import DATA,load


def table(key,body):
    (DATA.parents[1]/'tables'/f'channel_splits_{key}.tex').write_text(
        ''.join(' & '.join(map(str,line))+r' \\'+'\n' for line in body))


def gold(rows):
    t=np.asarray([targets(*r) for r in rows])
    return np.stack([15+t//100,15+t//10%10,15+t%10,np.full_like(t,198)],axis=-1)


def free(rows,parts,names,bs):
    ids,controls,gaps=[np.concatenate([p[k] for p in parts],axis=1) for k in ('ids','controls','gaps')]
    assert [len(p['ids'][0]) for p in parts]==[min(bs,len(rows)-i) for i in range(0,len(rows),bs)]
    assert ids.shape==gaps.shape==(len(names),len(rows),4)
    assert controls.shape==(6,len(rows),4)
    assert max(p['error'] for p in parts)<.005 and np.isfinite(gaps).all() and gaps.min()>=0
    for x in (ids,controls):assert np.issubdtype(x.dtype,np.integer) and 0<=x.min()<=x.max()<151936
    diffs=[int((ids[k]!=controls[j]).any(1).sum()) for k,j in [(0,0),(0,2),(0,3),(1,4),(2,5)]]
    good=(controls[:2].transpose(1,0,2)==gold(rows)[:,:2]).all((1,2))
    return dict(zip(names,ids,strict=True)),good,diffs


def digits(x,n):
    z=np.array(x)
    assert z.shape==(2*n,3) and np.issubdtype(z.dtype,np.integer) and 0<=z.min()<=z.max()<10
    return z.reshape(n,2,3)+15


def paths(label,rule,ys):
    return np.stack([ys[label+'_'+h] for h in ('high','low')],axis=1)


def measure(rule,y,z,rows,good):
    wanted=gold(rows)
    goal=wanted[:,2+2*rule:4+2*rule]
    other=wanted[:,4-2*rule:6-2*rule]
    hit=(y==goal).all(1)
    against=(y==other).all((1,2))
    supplied=(z==goal[:,:,:3]).all(1)
    both=hit.all(1)
    def summary(valid):
        def c(x):return int((x&valid).sum())
        prefix=np.logical_and.accumulate(hit,axis=1)
        return dict(n=int(valid.sum()),supplied=[c(w) for w in supplied.T],
                    teacher=c(supplied.all(1)),free=[c(w) for w in hit.T],
                    prefix=[c(w) for w in prefix.T],wrong_rule=c(against),
                    free_only=c(both&~supplied.all(1)),teacher_only=c(~both&supplied.all(1)))
    return dict(raw=summary(np.ones(len(y),bool)),eligible=summary(good)),both


def main():
    source=load('q25_channel_splits')
    saved=load('q25_channel_fit')
    earlier=load('q25_channel_test_original')
    check_meta(source,'q25','original')
    assert source['prototypes']==saved['prototypes']==earlier['prototypes']
    assert source['reference']=={k:v['sha256'] for k,v in saved['fits'].items()}
    assert list(source['runs'])==folds() and (source['steps'],source['rate'])==(STEPS,LR)
    rows=grid()
    assert len(rows)==672 and source['cases']==rows==earlier['cases']
    ref,ok,_=free(rows,earlier['parts'],earlier['names'],earlier['bs'])
    n=np.asarray(rows)[:,0]
    names=[key_for(a,s,'binary') for a,s in spec()]
    arms=['original','full','actual']+[k+'_'+p for k in names for p in ('high','low')]
    output=dict(checks={},tests={},training={},comparisons={},endpoints={})
    checks,summary,paired,detail,ends,coverage=[],[],[],[],[],[]
    allresults={}
    for key,r in source['runs'].items():
        idx=evaluation(key)
        train=split(key)
        val=[rows[i] for i in idx]
        assert r['indices']==idx and r['train']==train and r['arms']==arms and list(r['fits'])==names
        ids,good,diffs=free(val,r['parts'],arms,source['bs'])
        coverage.append([key,len(train),len(set(v[0] for v in train)),len(idx),int(ok[idx].sum())])
        if key=='tens':
            own,tgood,dc=free(train,r['training_free'],arms,source['bs'])
            diffs+=dc
        mismatch={label:int((ids[label]!=ref[label][idx]).any(1).sum())
                  for label in (arms if key=='tens' else arms[:3])}
        output['checks'][key]=dict(n=len(idx),valid=int(good.sum()),diff=diffs,
                                  mismatch=mismatch,state=int((good!=ok[idx]).sum()))
        checks.append([key,len(idx),int(good.sum()),int((good!=ok[idx]).sum()),
                       sum(diffs),*[mismatch[name] for name in arms[:3]],
                       sum(v for k,v in mismatch.items() if k not in arms[:3])])
        pred={}
        for (a,s),label in zip(spec(),names,strict=True):
            h=r['fits'][label]
            assert (h['account'],h['seed'],h['mode'])==(a,s,'binary')
            x=unpack(h)
            assert x.shape==tuple(saved['shape']) and np.isin(x,[0,1]).all()
            loss=np.asarray(h['loss'])
            assert loss.shape==(STEPS,) and (loss>=0).all() and np.isfinite(loss).all()
            fit=digits(h['digits'],382)
            if key=='tens':
                assert {k:v for k,v in h.items() if k!='test_digits'}==saved['fits'][label]
                out,_=measure(a,paths(label,a,own),fit,train,tgood)
                output['training'][label]=out
            pred[label]=(paths(label,a,ids),digits(h['test_digits'],len(idx)))
        endpoints={(t[0],t[1]) for t in train}
        seen=np.array([int((nn,b) in endpoints)+int((nn,d) in endpoints) for nn,b,d in val])
        allresults[key]=(idx,pred,seen)
    rng=np.random.default_rng(5172)
    print('checks',[(k,x['state'],sum(x['mismatch'].values()),sum(x['diff']))
                     for k,x in output['checks'].items() if x['state'] or any(x['mismatch'].values()) or sum(x['diff'])])
    for (a,s),name in zip(spec(),names,strict=True):
        got={}
        train=output['training'][name]
        print('fitted',a,s,train['raw'])
        result=output['tests'][name]={}
        for q in QUESTION:
            y=np.zeros((672,2,4),dtype=int)
            z=np.zeros((672,2,3),dtype=int)
            seen=np.full(672,-1)
            for j,r in enumerate(rows):
                idx,pred,observed=allresults[group(q,r)]
                i=idx.index(j)
                y[j],z[j],seen[j]=pred[name][0][i],pred[name][1][i],observed[i]
            assert np.all(seen>=0)
            if q in ('tens','number'):assert np.all(seen==0)
            if q in ('before','after'):assert np.all(seen<=1)
            rec,hit=measure(a,y,z,rows,ok)
            got[q]=hit
            rec['by_endpoint']={str(h):[int((ok&(seen==h)).sum()),int((hit&ok&(seen==h)).sum())]
                                for h in range(3)}
            ends.append([a,s,q,*[i for p in rec['by_endpoint'].values() for i in p]])
            result[q]=rec
        print('test',a,s,[v['eligible']['prefix'][-1] for v in result.values()])
        for q,stats in {'train':train,**result}.items():
            u=stats['raw']
            v=stats['eligible']
            summary.append([a,s,q,*u['supplied'],u['teacher'],*u['prefix'],u['free_only'],u['teacher_only']])
            detail.append([a,s,q,v['n'],*v['supplied'],v['teacher'],v['free'][1],*v['prefix'],v['wrong_rule']])
        effects=output['comparisons'][name]={}
        for j,k in combinations(QUESTION,2):
            d=effects[k+'-'+j]=contrast(n,ok,got[k],got[j],rng)
            paired.append([a,s,k,j,d['wins'],d['loss'],*[f'{x:.1f}' for x in (d['difference'],*d['ci'])]])
    for k,b in [('checks',checks),('coverage',coverage),('all',summary),('eligible',detail),('ends',ends),
                ('paired0',paired[:30]),('paired1',paired[30:])]:table(k,b)
    (DATA.parent/'channel_splits.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()

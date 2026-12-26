"""Reconstruct Qwen4 group selection and the expert factor tests from raw token IDs."""
import json
import gzip
import consensus_report
import individual_report
import numpy as np
from pathlib import Path
from panel import sample
from scoring import load,Scores
from plans import Edit
from groups_plan import (singles,plans,choose,arms,phase_plans,ALL,KV,SITE,RECEIVER,
                         name,candidates,outside)
ROOT=Path(__file__).resolve().parent

def basic(rows,meta):
    n,b,d=np.asarray(rows).T[:3]
    def answer(x):return np.asarray([[meta['digits'][int(t)]for t in str(a)]+meta['nl']for a in x])
    return answer(n*b),answer(n*d)

def details(raw,ref,tgt,ok):
    n=int(ok.sum())
    assert n>0
    expected={k:np.asarray(t) for k,t in raw.items()}
    results={}
    for k,v in expected.items():
        assert v.shape==ref.shape
        correct=(v==tgt).all(1)
        results[k]=dict(correct=int((ok&correct).sum()),raw=int(correct.sum()),
                 first=int((ok&(v[:,0]==tgt[:,0])).sum()),base=int((ok&(v==ref).all(1)).sum()))
    return results

def group_dev(meta):
    order=singles()
    o=load('q4_groups_dev')
    assert o['meta']==meta and o['order']==list(order)
    assert o['pairs']==list(map(list,sample('dev')))
    expected={'identity':[Edit(SITE,'v',src=0)],'anchor':[Edit(SITE,'v')],**plans(order)}
    assert o['plans']==json.loads(json.dumps({k:[vars(e)for e in v] for k,v in expected.items()}))
    assert set(o['ids'])==set(o['digit_logits'])==set(o['plans'])|{'reference','clean','target'}
    dev=Scores(o)
    assert dev.native_first.all()
    for key in ('ids','digit_logits'):
        assert o[key]['identity']==o[key]['reference']
        assert o[key][name(ALL)]==o[key]['anchor']
    choice=choose(dev,order)
    assert o['choice']==choice
    keep=tuple(choice['selected'])
    baseline=dev.hits[name(ALL)]&dev.ok
    out=dict(n=int(dev.ok.sum()),order=list(order),choice=choice,groups=len(candidates(order)),
             all=int(baseline.sum()),sizes={},plus={},singles=[],retained=int((dev.hits[name(keep)]&baseline).sum()))
    assert out['retained']*10>=out['all']*9
    for h in ALL:
        out['singles'].append(dict(head=h,only=dev.count(name((h,))),
                drop=dev.count(name(outside((h,)))),margin=dev.rank(name((h,)))[1]))
    for n in range(1,17):
        groups=[g for g in candidates(order)if len(g)==n]
        best=max(groups,key=lambda g:dev.rank(name(g)))
        out['sizes'][str(n)]=dict(n=len(groups),best=best,hits=dev.count(name(best)),
             retained=max(int((dev.hits[name(g)]&baseline).sum())for g in groups))
    out['plus']={str(i):dev.count(f'plus{i}') for i in range(dev.levels) if i!=SITE}
    for label,hs in [('selected',keep),('pair',tuple(choice['pair'])),('original',tuple(sorted(order[:2]))),
                    ('first',KV[0]),('second',KV[1])]:
        out[label]=dev.count(name(hs))
    return out

def group_test(meta,dev):
    o=load('q4_groups_test')
    assert o['meta']==meta and o['choice']==dev['choice']
    assert o['pairs']==list(map(list,sample('test')))
    assert o['plans']==phase_plans(arms(o['choice'],tuple(dev['order'])))
    y=o['ids']
    assert set(y)==set(o['plans'])|{'clean','target'}
    assert y['clean']==y['identity']
    base,tgt=basic(o['pairs'],meta)
    ok=(np.asarray(y['clean'])==base).all(1)&(np.asarray(y['target'])==tgt).all(1)
    inst={k:(v==tgt).all(1) for k,v in y.items()}
    out=dict(n=int(ok.sum()),arms=details(y,base,tgt,ok),comparisons={})
    for label,orig in [('selected','primary'),('both','primary'),('best_pair','original_pair'),
                 ('one_query','selected'),('both_selected','both')]:
        a,b=inst[label],inst[orig]
        out['comparisons'][label+'-'+orig]=dict(gains=int((ok&a&~b).sum()),losses=int((ok&~a&b).sum()),
                     retained=int((ok&a&b).sum()))
    return out

def routing(o):
    source=o['route']
    labels=['clean','target','A','B']if o['mode']=='opposed' else ['clean','target','value']
    assert set(source)==set(labels)|{k+'_weight' for k in labels}
    n=len(o['cases'])
    for k in labels:
        idx=np.asarray(source[k])
        w=np.asarray(source[k+'_weight'])
        assert idx.shape==w.shape==(n,8)
        assert (np.diff(np.sort(idx,axis=1),axis=1)>0).all()
        assert 0<=idx.min()<=idx.max()<=255 and np.isfinite(w).all() and (w>=0).all()
    out={}
    for label in labels[1:]:
        a=np.asarray(source['clean'])
        b=np.asarray(source[label])
        same=(a[:,:,None]==b[:,None,:]).any(2).sum(1)
        out[label]=dict(common=float(same.mean()),hist=np.bincount(same,minlength=9).tolist(),
                    identical=int((same==8).sum()))
    return out

def experts(meta,mode):
    o=load('q4_experts_'+mode)
    assert o['meta']==meta and (o['site'],o['receiver'])==(SITE,RECEIVER)
    assert o['mode']==mode
    rows=o['cases']
    y=o['ids']
    a,b=basic(rows,meta)
    ids={k:np.asarray(v) for k,v in y.items()}
    if mode=='free':
        assert rows==list(map(list,sample('test')))
        assert set(y)=={'clean','target','value'}|{f'b{i}m{j}'for i in range(2)for j in range(8)}
        assert y['clean']==y['b0m0'] and y['value']==y['b1m7']
        ok=(ids['clean']==a).all(1)&(ids['target']==b).all(1)
        count=details(y,a,b,ok)
        unrestricted=ok&(ids['value']==b).all(1)
        for k,v in ids.items():
            count[k]['retained']=int((unrestricted&(v==b).all(1)).sum())
    else:
        ref=json.load(gzip.open(ROOT.parent/'circuit/data/crossed.json.gz'))
        assert rows==ref['pairs']
        assert set(y)=={'clean','target','A','B'}|{p+str(j) for p in 'AB'for j in range(8)}
        assert y['clean']==y['A0']==y['B0']
        assert all(t.shape==(len(rows),1)for t in ids.values())
        a,b=a[:,0],b[:,0]
        n,r,d,m,z=np.array(rows).T
        assert np.array_equal(n*r//100,m*d//100)
        assert np.array_equal(n*d//100,z*r//100)
        ok=(ids['clean'][:,0]==a)&(ids['target'][:,0]==b)&(ids['A'][:,0]==a)&(ids['B'][:,0]==b)
        count={}
        for j in range(8):
            c,e=(ids[k+str(j)][:,0] for k in 'AB')
            count[str(j)]={key:int((ok&(c==u)&(e==v)).sum())for key,u,v in [
                ('digit',a,b),('multiplier',b,a),('unchanged',a,a),('both_new',b,b)]}
    return dict(arms=count,n=int(ok.sum()),total=len(ok),route=routing(o))

def report(row,partial=False):
    meta=row['meta']
    out={}
    for code,label in [('groups_dev','dev'),('groups_test','test'),('experts_opposed','opposed'),('experts_free','free')]:
        if partial and not (ROOT/'data'/f'q4_{code}.json.gz').exists():continue
        if label=='dev':out[label]=group_dev(meta)
        elif label=='test':out[label]=group_test(meta,out['dev'])
        else:out[label]=experts(meta,label)
    out['consensus']=consensus_report.evaluate(meta,partial)
    out['individual']=individual_report.evaluate(meta,partial)
    return out

def save(measures,table):
    kernel=measures.get("q4",{}).get("kernel",{})
    if "free" in kernel:
        rows=kernel["free"]["rows"]
        conditions=dict(clean="Original",target="Alternative",before="Before",after="After",
                        temporary="Temporary",suffix_pre="Both before",suffix_post="Both after",
                        rescue="Rescue",best="Best",second="Second",pair="Pair",rest="Rest",
                        v="All",vE="At E",vL="Later",vM="Hold M32")
        assert set(conditions)==set(rows)
        table("q4_precision",[[name,*[rows[k][q] for q in
            ("fixed","vendor","fixed_only","vendor_only","tokens")]] for k,name in conditions.items()])
    info=measures.get('q4',{}).get('localization',{})
    consensus_report.save(info.get('consensus'),table)
    individual_report.save(info.get('individual'),table)
    if 'test' in info:
        t=info['test']
        a=t['arms']
        labels={'primary':'All','original_pair':'Top two singles','best_pair':'Best pair',
           'first_group':'Heads 0--7','second_group':'Heads 8--15',
           'selected':'Selected','rest':'Complement','one_query':'Selected at E','later_queries':'Selected later',
           'second':'Second site','both':'Both sites','both_selected':'Selected and second'}
        for h in info['dev']['choice']['selected']:labels['drop'+str(h)]='Omit H'+str(h)
        table('q4_groups',[[label,*[a[k][field]for field in ['first','correct','base','raw']]]for k,label in labels.items()])
    if 'free' in info and 'opposed' in info:
        f=info['free']['arms']
        o=info['opposed']['arms']
        terms=[]
        for j in range(8):
            terms.append(['Y'if j&bit else '--' for bit in (1,2,4)]+
                [f[f'b{i}m{j}'][x]for i in [0,1]for x in ['first','correct','retained']]+
                [o[str(j)][x]for x in ['digit','multiplier','unchanged']])
        table('q4_experts',terms)

def control(meta,partial=False):
    dev=load('q4_dev')
    v=load('q4_vendor_controls')
    assert v['pairs']==dev['pairs'] and v['bs']==dev['bs']==18
    expected=dict(meta,experts='vendor')
    assert v['meta']==expected
    results={}
    for field,o in [('vendor',v),('fixed',dev)]:
        checks={}
        for label in ['identity','sham']:
            def difference(name):
                a=np.array(o[name][label])
                x=np.array(o[name]['reference'])
                assert a.shape==x.shape and len(a)==54
                return dict(rows=int((a!=x).any(1).sum()),maximum=float(abs(a-x).max()))
            checks[label]={'predictions':difference('ids')['rows'],'logits':difference('digit_logits')}
        results[field]=checks
    assert all(not q['predictions'] and not q['logits']['maximum']for q in results['fixed'].values())
    if partial and not (ROOT/'data/q4_vendor_free.json.gz').exists():return results
    a,b=load('q4_free'),load('q4_vendor_free')
    assert b['meta']==expected and a['meta']==meta
    for k in ['pairs','bs','receiver','selected','site','split']:assert a[k]==b[k]
    assert a['bs']==10 and a['pairs']==list(map(list,sample('test')))
    assert set(a['ids'])==set(b['ids']) and len(a['ids'])==16
    base,goal=basic(a['pairs'],meta)
    def score(x):
        y=np.array(x)
        assert y.shape==goal.shape
        return y
    data=[{k:score(v)for k,v in o['ids'].items()}for o in [a,b]]
    valid=[(x['clean']==base).all(1)&(x['target']==goal).all(1)for x in data]
    common=valid[0]&valid[1]
    res=dict(n=[int(u.sum())for u in valid],common=int(common.sum()),rows={})
    for k in data[0]:
        x,y=data[0][k],data[1][k]
        z=base if k=='clean'else goal
        i=(x==z).all(1)
        j=(y==z).all(1)
        res['rows'][k]=dict(fixed=int((i&common).sum()),vendor=int((j&common).sum()),
              fixed_raw=int(i.sum()),vendor_raw=int(j.sum()),diff=int((i!=j).sum()),
              tokens=int((x!=y).any(1).sum()),fixed_only=int((i&~j&common).sum()),
              vendor_only=int((j&~i&common).sum()))
    for field in ['diff','tokens']:res[field]=sum(v[field]for v in res['rows'].values())
    results['free']=res
    return results

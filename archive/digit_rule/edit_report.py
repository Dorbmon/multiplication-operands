"""Rescore the causal tests on registered channels without a model or GPU."""
import json,sys
import numpy as np
from factors import ROOT,Rule,DATA,name,SITES,PROMPTS
from edits import standard,read_record,cases,interventions,K
from scoring import load

def count(x):return int(np.count_nonzero(x))

def verify(key,tag,panel,out,rule,masks):
    assert out['meta']==dict(load(key+'_dev')['meta'],prefix=PROMPTS[tag])
    assert out['table_bs']==(54 if key=='q25'else 48)
    assert out['cases']==cases(panel)
    labels=interventions(panel)
    assert out['arms']==json.loads(json.dumps(labels))and list(out['arms'])==list(labels)
    for i,k in enumerate(rule.blocks):
        m=masks[k]
        step=rule.width
        v=np.array(out['variance'][str(k)])
        assert len(v)==step and np.isfinite(v).all()and v.min()>=0
        w=np.mean(rule.w[:,i*step:(i+1)*step]**2,axis=0)
        size=len(m['128'])
        for field,a in [('variance',v),('weighted',v*w)]:
            m[field]=np.argsort(-a,kind='stable')[:size].tolist()
        assert out['masks'][str(k)]==m
    for k in K:assert sum(len(t[str(k)])for t in masks.values())==k
    n,b,d=np.asarray(out['cases']).T
    assert np.all(b!=d)and np.all(n*b//100!=n*d//100)
    dig=np.asarray(out['meta']['digits'])
    rows=[]
    for i,q in enumerate(out['parts']):
        ids=np.array(q['ids'])
        logits=np.array(q['logits'])
        assert ids.min()>=0 and ids.shape==(len(labels),min(len(n)-i*out['bs'],out['bs']),1 if panel=='first'else 4)
        assert logits.shape==(*ids.shape,10)and np.isfinite(logits).all()
        true=np.isin(ids,dig)
        assert np.array_equal(ids[true],dig[logits.argmax(-1)[true]])
        rows.append((ids,logits[:,:,0]))
    y=np.concatenate([q[0]for q in rows],axis=1)
    z=np.concatenate([q[1]for q in rows],axis=1)
    assert len(y[0])==len(n)
    ids=dict(zip(labels,y))
    scores=dict(zip(labels,z))
    for collection in [ids,scores]:
        assert np.array_equal(collection['clean'],collection['sham'])
    assert np.array_equal(ids['clean'][:,0],ids['later'][:,0])
    assert np.array_equal(scores['clean'],scores['later'])
    assert np.array_equal(ids['later'][:,0],ids['clean'][:,0])
    def truth(p):
        a=np.array([[*dig[[int(q) for q in str(t)]],*out['meta']['nl']]for t in p])
        return a[:,:y.shape[2]]
    target,base=truth(n*d),truth(n*b)
    ok=(target==ids['target']).all(1)&(base==ids['clean']).all(1)
    first=(target[:,0]==ids['target'][:,0])&(base[:,0]==ids['clean'][:,0])
    assert np.all(first[ok])
    def margin(v):
        t=np.arange(len(n))
        return v[t,n*d//100]-v[t,n*b//100]
    left,inv=np.unique(n[ok],return_inverse=True)
    w=np.random.default_rng(2537).multinomial(len(left),np.ones(len(left))/len(left),10000)
    total=w@np.bincount(inv)
    def contrast(hit,ref):
        delta=hit[ok].astype(int)-ref[ok].astype(int)
        vals=(w@np.bincount(inv,weights=delta))/total
        return dict(gains=count(delta>0),losses=count(delta<0),mean=float(delta.mean()),ci=np.quantile(vals,[.025,.975]).tolist())
    predictions={}
    info=dict(total=len(ok),eligible=count(ok),eligible_first=count(first),groups=len(left),
              arms={},movement={},overlap={})
    if panel=='first':
        assert np.array_equal(ok[::2],ok[1::2])
        assert np.array_equal(ids['clean'][::2],ids['target'][1::2])
        assert np.array_equal(ids['target'][::2],ids['clean'][1::2])
        info['eligible_pairs']=count(ok[::2])
    for k in labels:
        v=ids[k]
        hit=predictions[k]=np.all(v==target,1)
        q=info['arms'][k]=dict(first=count(ok&(v[:,0]==target[:,0])),exact=count(ok&hit),
            raw=count(hit),retained=count(ok&hit&np.all(ids['read']==target,1)),
            original=count(ok&np.all(v==base,1)),mean=float((margin(scores[k])-margin(scores['clean']))[ok].mean()))
        if panel=='first':q['both']=count(ok[::2]&hit[::2]&hit[1::2])
    for x in ['variance','weighted',*['random'+str(i)for i in range(5)]]:
        info['overlap'][x]=sum(len(set(m['128'])&set(m[x]))for m in masks.values())
    for a,bs in [('read',['hold128','only128','copy128','insert128','restore_estimate128']),
                 ('hold128',['hold_all','hold_weighted','hold_variance',*['hold_random'+str(i)for i in range(5)]]),
                 ('insert128',['later','insert_all']),
                 ('predict_estimate128',['predict_additive128','predict_adjusted128','predict_left_wrong128',
                     'predict_right_only128','insert128','later']),
                 ('restore_estimate128',['restore_additive128','restore_adjusted128','restore_left_wrong128',
                     'restore_right_only128','hold128'])]:
        for b in bs:info['movement'][a+'-'+b]=contrast(predictions[a],predictions[b])
    return info

def save(tag,rows):
    path=ROOT.parent/'tables'/('rule_native_'+tag+'.tex')
    path.write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n'for row in rows))

def render(all_):
    names=dict(clean='Original',target='Alternative',read='Read',later='Later',sham='Sham',
          hold_all='Hold all',insert_all='Give all',hold_last='Hold last',hold_prev='Hold previous',
          hold_early='Hold earlier',hold_variance='Variance',hold_weighted='Weighted')
    for k in K:
        for op,label in [('hold','Hold'),('only','Allow'),('copy','Copy'),('insert','Give')]:
            names[op+str(k)]=label+' '+str(k)
    for j in range(5):names['hold_random'+str(j)]='Random '+str(j)
    suffixes=dict(estimate='full',left_wrong='other',right_only='right',additive='add',adjusted='size',
                centered='mixed',opposite='reverse')
    for k in (32,128):
        for action,a in [('predict','P'),('restore','R')]:
            for method,m in suffixes.items():
                key=action+'_'+method+str(k)
                if key in interventions('free'):names[key]=a+str(k)+' '+m
    rows=[]
    for panel in ('first','free'):
        which=[all_[key+'_'+p+'_'+panel]for key in SITES for p in PROMPTS]
        table=[]
        for tag,x in [('Eligible','eligible'),('All','total')]:
            r=[tag]
            for v in which:r.extend([v[x],'--','--','--'])
            table.append(r)
        assert set(names)==set(interventions(panel))
        for key in interventions(panel):
            row=[names[key]]
            for v in which:
                d=v['arms'][key]
                for item in (('exact','both','raw')if panel=='first'else('first','exact','raw')):
                    row.append(d[item])
                row.append(f"{d['mean']:.1f}")
            table.append(row)
        save(panel,table)
        for tag in ('read-hold128','predict_estimate128-predict_additive128','restore_estimate128-hold128'):
            r=[dict(first='Digit',free='Free')[panel],dict(zip(['read-hold128','predict_estimate128-predict_additive128',
                 'restore_estimate128-hold128'],['Hold','Predict','Restore']))[tag]]
            for v in which:
                z=v['movement'][tag]
                r.extend([z['gains'],z['losses'],*[f'{100*g:.1f}'for g in z['ci']]])
            rows.append(r)
    save('contrasts',rows)

def main(partial=False):
    results={}
    for key in SITES:
        if partial and not (DATA/(name(key,'original','small')+'.npz')).exists():continue
        orig=Rule(name(key,'original','small'))
        masks=standard(key)
        prior=None
        for tag in PROMPTS:
            for panel in ['first','free']:
                suffix=key+'_'+tag+'_'+panel
                label='edit_'+suffix
                if partial and not (DATA/(label+'.json.gz')).is_file():continue
                t=read_record(label)
                if prior is not None:assert prior==t['variance']
                prior=t['variance']
                v=results[suffix]=verify(key,tag,panel,t,orig,masks)
                print(suffix,v['eligible'],[v['arms'][a]['exact']for a in ['read','later','hold128','only128',
                    'copy128','insert128','hold_weighted','hold_variance','predict_estimate128','predict_additive128',
                    'restore_estimate128','restore_additive128']])
    if len(results)==8:render(results)
    (ROOT/'edit_results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main('--partial'in sys.argv)

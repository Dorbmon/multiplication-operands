"""Rescore all interventions in the recurrent layer, including identity tests."""
import json,sys
import numpy as np
from plan import pairs,grid,table,ROOT,DATA,PROMPTS
from rec_plan import controls,selection,choose,development_pairs,PARTS,CODES,GROUPS
from measure import count,rows

def score(index,obs,source,plans):
    assert set(obs['scores'])==set(obs['ids'])==set(plans)
    d=np.array(source['meta']['digits'])
    h=np.array(grid()).prod(1)//100
    left=np.array(grid())[:,0]
    a,b=index.T
    assert (left[a]==left[b]).all()and(h[a]!=h[b]).all()
    valid=np.asarray(source['obs']['native'])==d[h]
    ok=valid[a]&valid[b]
    assert ok.any()
    dest=d[h[b]]
    base=d[h[a]]
    group,inv=np.unique(left[a[ok]],return_inverse=True)
    weights=np.random.default_rng(3839).multinomial(len(group),np.ones(len(group))/len(group),10000)
    denom=weights@np.bincount(inv)
    def spread(diff):
        nums=weights@np.bincount(inv,weights=diff[ok])
        return np.quantile(nums/denom,[.025,.975]).tolist()
    reverse=np.full(len(a),-1,dtype=int)
    lookup={tuple(row):i for i,row in enumerate(index.tolist())}
    for i,(u,v)in enumerate(index):
        reverse[i]=lookup[v,u]
    assert (reverse>=0).all()and (ok[reverse]==ok).all()
    positions=np.arange(len(index))
    def margin(x):
        t=np.array(x)
        return t[positions,h[b]]-t[positions,h[a]]
    m0=margin(np.array(source['obs']['digits'])[a])
    ref=margin(obs['scores']['full'])
    yes=np.asarray(obs['ids']['full'])==dest
    output=dict(n=len(a),eligible=count(ok),groups=len(group),arms={})
    for k,y in obs['ids'].items():
        ids=np.array(y)
        logit=np.array(obs['scores'][k])
        assert logit.shape==(len(a),10) and np.isfinite(logit).all()
        digit=np.isin(ids,d)
        assert ids.shape==a.shape and ids.min()>=0 and np.array_equal(ids[digit],d[logit[digit].argmax(1)])
        hit=ids==dest
        move=margin(logit)
        output['arms'][k]=dict(way=count(hit&ok),both=count(ok&hit&hit[reverse])//2,
            raw=count(hit),base=count(ok&(ids==base)),gain=count(ok&hit&~yes),loss=count(ok&yes&~hit),
            margin=float((move-m0)[ok].mean()),gap=float((move-ref)[ok].mean()),ci=spread(move-ref))
    return output

def verify(tag,rank):
    original=table(tag)
    data=table('delta_'+tag)
    prior=table('path_'+tag)
    assert data['meta']==prior['meta']==original['meta'] and data['bs']==prior['bs']
    assert data['rank']==rank and data['plans']==controls(rank['order'])and data['source']==tag
    index=pairs()
    assert index.tolist()==data['index']
    ans=data['test']
    for k in ('ids','scores'):
        for z,w in [('same','same'),('full','full'),('frozen','without_A38')]:
            assert ans[k][z]==prior['freeze'][k][w]
        for i,j in [('heads','hold_output'),('allgate','hold_gate'),('allcore','hold_core'),
                    ('native_both','native_right'),('swap_both','swap_right')]:
            assert ans[k][i]==ans[k][j]
    outcome=score(index,ans,original,data['plans'])
    if tag=='original':
        dev=development_pairs()
        assert data['development']==dev.tolist()
        outcome['dev']=score(dev,data['dev'],original,selection())
    return outcome

def fmt(x):return f'{x:.2f}'
def tables(stats,rank):
    x=stats['original']
    d=x['dev']['arms']
    heads=[]
    for j,i in enumerate(rank['order']):
        k='h'+str(i)
        heads.append([j+1,i,d[k]['way'],d[k]['both'],fmt(d[k]['margin']),fmt(d[k]['gap'])])
    rows('delta_heads',[[*a,*b]for a,b in zip(heads[:16],heads[16:])])
    sections=[('Whole','full'),('Original','same'),('Held','frozen')]
    base=sections+[('Head '+str(q),'hold'+str(q))for q in GROUPS]+[('Only '+str(q),'only'+str(q))for q in GROUPS]
    base+=[('Gate '+str(q),'z'+str(q))for q in GROUPS]+[('Core '+str(q),'core'+str(q))for q in GROUPS]
    base+=[('All heads','heads'),('All gates','allgate'),('All cores','allcore')]
    def fields(items):
        out=[]
        for label,k in items:
            r=[label]
            for t in stats.values():
                a=t['arms'][k]
                r+=[a[w]for w in ['way','both','gain','loss']]+[fmt(a['margin']),*map(fmt,a['ci'])]
            out.append(r)
        return out
    rows('delta_groups',fields(base))
    labels={'qkv':'QKV','controls':'Decay, update','decay':'Decay','write':'Update',
         'query':'Q','key':'K','value':'V','gate':'Gate','inject':'Injection','core':'Core','output':'Raw'}
    other=[(a+' '+labels[k],p+'_'+k)for k in CODES if k!='all'for a,p in [('Hold','hold'),('Only','only')]]
    rows('delta_parts',fields(sections+other))
    inputs=[(mode+' '+k,p+'_'+k.lower())for mode,p in [('Base','native'),('Edit','swap')]
            for k in ['Right','Memory','Lag','Equals','Prompt']]
    rows('delta_history',fields(sections+inputs))

def main(partial=False):
    orig=table('delta_original')
    rank=choose(development_pairs(),orig['dev'],orig['meta'],table('original')['obs']['native'])
    print('rank',rank)
    results={}
    for key in PROMPTS:
        if partial and not (DATA/('delta_'+key+'.json.gz')).exists():continue
        o=results[key]=verify(key,rank)
        print(key,o['eligible'])
        for k,v in o['arms'].items():
            print(k,v['way'],v['both'],fmt(v['margin']))
    if len(results)==2:tables(results,rank)
    (ROOT/'recurrent_results.json').write_text(json.dumps(results,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main('--partial'in sys.argv)

"""Audit all selection decisions and conditional refits of the sparse decoder."""
import json
import numpy as np
from compact_plan import compact,search,alternatives,hits
from plan import grid,ALL

def measure(load,evaluate,table):
    d=load('compact')
    ref=load('upper_test')
    assert d['bs']==ref['bs'] and d['meta']==ref['meta']
    assert d['dev']==grid('dev')and d['test']==grid('test')
    assert d['base']==load('upper_dev')['ids']['pair_history_first_kv']
    used=[{}for _ in d['steps']]
    def reply(i,k,g):
        used[i][k]=g
        y=d['steps'][i][k]
        assert np.shape(y)==(len(d['dev']),4)
        return y
    chosen,history=search(d['dev'],d['base'],reply)
    assert all(set(u)==set(v) for u,v in zip(used,d['steps']))
    def freeze(x):return json.loads(json.dumps(x))
    assert d['selected']==freeze(chosen) and d['path']==freeze(history)
    assert d['plans']==freeze(compact(chosen))
    ids=d['ids']
    assert set(ids)==set(compact(chosen))
    assert ids['full']==ref['ids']['pair_history_first_kv']
    scores,ok=evaluate(d['test'],dict(native=ref['ids']['native'],**ids))
    for k,r in scores.items():r['retained']=int((ok[k]&ok['full']).sum())
    rows=[]
    for k,g in chosen.items():
        h=next(x for x in history if x['group']==g)
        rows.append([k[1:]+r'\%',sum(map(len,g)),*['{'+','.join(map(str,a))+'}'if a else '--'for a in g],
           h['correct'],h['kept'],*[scores[k]['correct'],scores[k]['retained'],scores[k+'_rest']['correct']]])
    table('compact',rows)
    omit=[]
    for name,g in chosen.items():
        for label,note in [('', 'Selected'),('_v','Values'),('_k','Keys'),('_digit','Digit means'),('_add','Additive'),('_token','Last token')]:
            r=scores[name+label]
            omit.append([name[1:]+r'\%',note,*[r[k]for k in ['short','long','correct','retained','kept','same']]])
        for label in alternatives(g):
            i,h=map(int,label.split('_'))
            r=scores[name+'_omit'+label]
            omit.append([name[1:]+r'\%','Omit '+('TUR'[i])+', H'+str(h),*[r[k]for k in ['short','long','correct','retained','kept','same']]])
    table('omit',omit)
    return dict(steps=len(history),trials=sum(map(len,d['steps'])),selected=chosen,path=history,scores=scores)

def later(load,evaluate,table):
    from later_plan import name,head_search,mlp_search,tests,layers
    o=load('later')
    ref=load('compact')
    assert o['reads']==ref['selected']['r90'] and (o['bs'],o['meta'])==(ref['bs'],ref['meta'])
    assert o['full']==next(v for x,u in zip(ref['path'],ref['steps']) if x['group']==o['reads'] for k,v in u.items() if k==x['choice'])
    counts=[0]*len(o['steps'])
    def step(i,k,group):
        counts[i]+=1
        return o['steps'][i][k]
    dev=grid('dev')
    chosen,path=head_search(dev,o['full'],o['start'],step)
    assert counts==list(map(len,o['steps'])) and o['history']==path and list(map(list,chosen))==o['chosen']
    assert np.shape(o['subsets'])==(256,261,4)
    assert o['subsets'][-1]==(o['steps'][-1][name(chosen[-1])]if chosen else o['start'])
    best,stats=mlp_search(dev,o['subsets'])
    assert best==o['mask'] and o['plans']==json.loads(json.dumps(tests(chosen,best)))
    assert set(o['plans'])==set(o['ids'])
    assert o['ids']['all']==ref['ids']['r90']
    baseline=load('upper_test')['ids']['native']
    measures,ok=evaluate(grid('test'),dict(native=baseline,**o['ids'],initial=ref['ids']['full']))
    for k,v in measures.items():
        for base in ['initial','all','heads','selected']:
            v[base]=int((ok[k]&ok[base]).sum())
    table('late_steps',[[i+1,b,h,r,n]for i,(b,h,r,n)in enumerate(path)])
    names={'all':'All later heads','none':'No later heads','trio':'Block 22 triple','22':'Block 22',
      'heads':'Added heads','rest':'Other heads','skip':'No MLPs','only20':'Only M20','selected':'Restricted',
      'selected_none':'No later heads','token':'Token','average':'Average','heads_token':'Token, all MLPs',
      'heads_average':'Average, all MLPs'}
    labels=['all','none','trio','22','heads','rest','skip','only20','selected','selected_none','token','average','heads_token','heads_average']
    names['none']='None, all MLPs'
    for i,h in chosen:
        lab='omit_'+name((i,h))
        labels.append(lab)
        names[lab]=f'Omit B{i}.H{h}'
    for i in layers(best):
        lab='omit_m'+str(i)
        labels.append(lab)
        names[lab]='Omit M'+str(i)
    if best==255:labels=[k for k in labels if k not in ("selected","selected_none","heads_token","heads_average")]
    table('late',[[names[k],*[measures[k][h] for h in ('short','long','correct','all','heads','kept','same')]]for k in labels])
    return dict(path=path,chosen=chosen,mask=best,layers=layers(best),mlps=stats,arms=measures,
                start=len(hits(dev,o['start'])),full=len(hits(dev,o['full'])))

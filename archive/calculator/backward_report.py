"""Replay the full block and head searches, including the final failed step."""
import json
import numpy as np
from plan import grid
from backward_plan import search, verify, NEW
from later_plan import name
from compact_plan import hits

def frozen(value):
    return json.loads(json.dumps(value))

def analyze(load,evaluate,table):
    data=load('backward')
    earlier=load('later')
    dev=grid('dev')
    assert data['bs']==earlier['bs'] and data['meta']==earlier['meta']
    assert data['reads']==earlier['reads']
    assert np.shape(data['subsets'])==(128,len(dev),4)
    assert data['subsets'][0]==earlier['start'] and data['subsets'][-1]==earlier['full']
    visited=[set() for _ in data['steps']]
    def lookup(i,k,_):
        assert k not in visited[i]
        visited[i].add(k)
        y=data['steps'][i][k]
        assert np.shape(y)==(len(dev),4)
        return y
    mask,selected,path,summary=search(dev,data['subsets'],lookup)
    assert all(keys==set(group)for keys,group in zip(visited,data['steps']))
    assert mask==data['pick'] and frozen(selected)==data['selected'] and path==data['path']
    plans=frozen(verify(selected,mask))
    assert plans==data['plans']
    results=dict(mask=mask,blocks=[17+i for i in range(7)if mask&(1<<i)],summary=summary,
                    path=path,heads=selected,trials=sum(map(len,visited)),full=len(hits(dev,earlier['full'])))
    for label,prefix in [('original',load('upper_test')['prefix']),('new',NEW)]:
        o=load('pruned_'+label)
        assert (o['meta'],o['bs'],o['reads'])==(data['meta'],data['bs'],data['reads'])
        assert o['prefix']==prefix and o['plans']==plans
        assert o['rows']==grid('test')
        demos={(int(e.split('*')[0]),int(e.split('*')[1].split('=')[0]))for e in prefix.splitlines()}
        assert not demos.intersection(map(tuple,o['rows']))
        ids=o['ids']
        assert set(ids)==set(plans)|{'native','validation'}
        assert ids['native']==ids['validation']
        if label=='original':
            for tag in ('all','none','trio'):assert ids[tag]==earlier['ids'][tag]
            assert ids['native']==load('upper_test')['ids']['native']
        metrics,correct=evaluate(o['rows'],ids)
        for k,m in metrics.items():
            for tag in ('all','start','chosen'):
                m[tag]=int((correct[k]&correct[tag]).sum())
        results[label]=metrics
    rows=[]
    keys={'native':'Ordinary','all':'All later heads','start':'Selected blocks','chosen':'Selected heads',
          'rest':'Remaining heads','none':'No later heads','trio':'Block 22 triple','constant':'Average writes',
          'token':'Last token','no_MLP':'No MLPs','one_MLP':'Only M20'}
    for i in range(16,24):keys['omitM'+str(i)]='Omit M'+str(i)
    for i,h in selected:keys['omit'+name((i,h))]=f'Omit B{i}.H{h}'
    assert set(keys)==set(plans)|{'native'}
    for k,lab in keys.items():
        rows.append([lab,*[results[s][k][metric] for s in ('original','new')for metric in ('correct','all','kept','same')]])
    table('pruned',rows)
    return results

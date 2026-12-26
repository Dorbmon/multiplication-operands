"""Does transplanting the earliest MLP write change the perceived multiplier?"""
import numpy as np
from panel import sample
from scoring import load
NAMES=['clean','target','alt','sham','M0','A0','block','fixed','restore','through','through_pair',
             'stop','stop_pair','natural']

def measure(k,r,attention=False):
    o=load(k+('_entrance' if attention else '_initial'))
    main='A0' if attention else 'M0'
    names=NAMES+['joint','via','clamp'] if attention else NAMES
    assert o['meta']==r['meta']and o['pairs']==list(map(list,sample('test')))
    assert o['pair']==r['heads'] and o['site']==r['selection']['edge']==r['selection']['full']
    ids={key:np.array(q)for key,q in o['ids'].items()}
    assert set(ids)==set(names)and all(t.shape==(200,4)for t in ids.values())
    assert np.array_equal(ids['sham'],ids['clean'])
    def label(y):return np.array([[o['meta']['digits'][int(c)] for c in str(x)]+o['meta']['nl'] for x in y])
    n,b,d=np.array(o['pairs']).T
    x,t=label(n*b),label(n*d)
    hits={key:(v==t).all(1)for key,v in ids.items()}
    ok=(ids['clean']==x).all(1)&hits['target']
    out=dict(n=int(ok.sum()),total=len(ok),arms={},contrasts={})
    for h,y in hits.items():
        out['arms'][h]=dict(exact=int((ok&y).sum()),raw=int(y.sum()),base=int((ok&(ids[h]==x).all(1)).sum()),
              first=int((ok&(ids[h][:,0]==t[:,0])).sum()),retained=int((ok&hits[main]&y).sum()))
    for a,z in [('M0','A0'),(main,'stop'),(main,'stop_pair'),(main,'through'),('through','natural')]:
        ix,iz=hits[a],hits[z]
        out['contrasts'][a+'-'+z]=dict(gains=int((ok&ix&~iz).sum()),losses=int((ok&iz&~ix).sum()))
    return out

def save(results,table,labels):
    rows=[]
    for k,q in results.items():
        if 'initial' not in q:continue
        r=q['initial']
        a=r['arms']
        rows.append([labels[k],r['n'],*[a[t]['exact']for t in ['block','A0','M0','fixed','restore','natural','through',
               'through_pair','stop','stop_pair']],a['M0']['raw']])
    table('series_initial',rows)

    rows=[]
    for k,q in results.items():
        if 'entrance' not in q:continue
        r=q['entrance']
        a=r['arms']
        rows.append([labels[k],r['n'],*[a[t]['exact']for t in ['block','A0','M0','joint','fixed','restore','clamp','via',
               'through','through_pair','stop','stop_pair']],a['A0']['raw']])
    table('series_entrance',rows)

"""Audit the causal replay of the commuted Qwen3.5 equations."""
import gzip
import json
import math
import numpy as np
from panel_shift import DATA, PREFIX, DIGIT
from reverse_plan import rows, design, SOFT, STATE, QK, LAG1, REST, ALL

FLAGS = (SOFT, STATE, QK, LAG1, REST)

def count(a):
    return int(np.count_nonzero(a))

def score(phase):
    with gzip.open(DATA / f'reverse_{phase}.json.gz') as f:
        d = json.load(f)
    assert d['phase'] == phase and d['rows'] == rows(phase)
    assert d['plans'] == design()
    meta = d['meta']
    assert meta['prefix'] == PREFIX and meta['digits'] == list(range(15,25)) and meta['nl'] == [198]
    assert (meta['name'],meta['revision']) == DIGIT['q35s'][:2]
    assert len(meta['layers']) == 24 and len(d['tokens']) == len(d['rows'])
    n,b,c = np.asarray(d['rows']).T
    for (v,j,k),p in zip(d['rows'],d['tokens']):
        assert p['pos'] == p['e'] - 4 == len(p['start']) - 5
        assert p['which'] == 0
        assert [i for i,(x,y) in enumerate(zip(p['start'],p['target'])) if x!=y] == [p['pos']]
        assert p['start'][-5] == 15+j and p['target'][-5] == 15+k
        assert p['start'][-3:-1] == [15+v//10,15+v%10]
        for field,num in [('base',v*j),('goal',v*k)]:
            assert p[field] == [15+int(i) for i in str(num)]+[198]
    base,goal = (np.array([p[k] for p in d['tokens']]) for k in ('base','goal'))
    y = {k:np.asarray(v) for k,v in d['ids'].items()}
    assert set(y) == {'clean','target'} | set(d['plans'])
    assert all(p.shape == base.shape and p.min() >= 0 for p in y.values())
    assert np.array_equal(y['m0'],y['clean']) and np.array_equal(y['m31'],y['target'])
    same = {k:(v==base).all(1) for k,v in y.items()}
    hits = {k:(v==goal).all(1) for k,v in y.items()}
    ok = same['clean'] & hits['target']
    out = dict(n=count(ok), total=len(ok),left=len(set(n[ok])),base=count(same['clean']),
               target=count(hits['target']), scores={}, contributions={}, changes={})
    for k,v in y.items():
        out['scores'][k] = dict(first=count(ok & (v[:,0]==goal[:,0])),goal=count(ok & hits[k]),
                                same=count(ok & same[k]),raw=count(hits[k]),exact_input=count(same[k]))
    def compare(a,z):
        p = hits[a].astype(int)-hits[z].astype(int)
        gains = count(ok & (p==1))
        losses = count(ok & (p==-1))
        ns,group=np.unique(n[ok],return_inverse=True)
        size=np.bincount(group)
        delta=np.bincount(group,weights=p[ok])
        weights=np.random.default_rng(1931).multinomial(len(ns),np.ones(len(ns))/len(ns),10000)
        return dict(gains=gains,losses=losses,both=count(ok&hits[a]&hits[z]),
                    positive=count(delta>0),negative=count(delta<0),total=len(ns),
                    interval=np.quantile((weights@delta)/(weights@size),[.025,.975]).tolist())
    contrasts = [('after5','after6'),('after14','after15'),('m31','holdO'),('m31','holdN'),
                 ('m31','holdOTU'),('giveO','giveN'),('firstSO','firstS'),('bothSO','bothS')]
    effects = []
    for f in FLAGS:
        # Average over all 120 possible entry orders of the five paths.
        # One feature can hurt in some contexts even when this mean is >0.
        effects_f = np.zeros(len(n))
        signs = []
        for m in range(ALL+1):
            if m&f: continue
            p = hits[f'm{m|f}'].astype(int) - hits[f'm{m}'].astype(int)
            effects_f += p / (5*math.comb(4,m.bit_count()))
            signs.append(int(p[ok].sum()))
        effects.append(effects_f)
        out['contributions'][f] = dict(mean=float(effects_f[ok].sum()),lo=min(signs),hi=max(signs))
        contrasts.append(('m31',f'm{ALL^f}'))
    assert np.allclose(sum(effects),hits['m31'].astype(int)-hits['m0'].astype(int))
    for a,z in contrasts:
        out['changes'][a+'-'+z] = compare(a,z)
    return out

def measure(table):
    result = {p:score(p) for p in ('test','screen')}
    def values(k):
        return [r['scores'][k][name] for r in result.values() for name in ('first','goal','same','raw')]
    table('reverse_masks',[[int(bool(m&f)) for f in FLAGS]+values('m'+str(m)) for m in range(ALL+1)])
    labels = {'after5':'From 5','after6':'From 6','after14':'From 14','after15':'From 15',
              'alone5':'Only 5','alone14':'Only 14','omit5':'Omit 5','omit14':'Omit 14',
              'five_and_fourteen':'Only 5,14','holdO':'Hold O','holdN':'Hold T,U','holdOTU':'Hold O,T,U',
              'giveO':'Give O','giveN':'Give T,U','giveOTU':'Give O,T,U'}
    for label,block in [('first','15'),('last','19'),('both','15,19')]:
        for source in ('S','O','SO','TU','SOTU'):
            labels[label+source] = block + ' / ' + ','.join(source)
    assert set(labels) == set(design())-{f'm{i}' for i in range(32)}
    table('reverse_sites',[[label]+values(k) for k,label in labels.items()])
    return result

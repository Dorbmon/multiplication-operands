"""The follow-up set search and comparisons in Qwen4. Pure CPU."""
import itertools
import numpy as np
from scoring import Scores,load,rank_heads
from plans import Edit

SITE=27
RECEIVER=32
ALL=tuple(range(16))
KV=(ALL[:8],ALL[8:])

def singles():
    dev=Scores(load('q4_dev'))
    heads=Scores(load('q4_heads'))
    site=dev.select()['edge']
    sel=rank_heads(dev,heads)[site]
    assert site==SITE and sel['receiver']==RECEIVER
    assert all(not heads.count(f'h{site}_{h}') for h in ALL)
    return tuple(sel['order'])

def outside(hs):return tuple(x for x in ALL if x not in hs)
def name(hs):return 'set'+'_'.join(str(x) for x in hs)
def candidates(order):
    groups={ALL}
    for kv in KV:
        for n in range(1,9):
            groups.update(itertools.combinations(kv,n))
    groups.update(itertools.product(*KV))
    groups.update(outside((x,)) for x in ALL)
    groups.update(tuple(sorted(order[:i])) for i in range(1,17))
    return sorted(groups,key=lambda t:(len(t),t))

def plans(order):
    out={name(hs):[Edit(SITE,'v',hs)] for hs in candidates(order)}
    out.update({f'plus{i}':[Edit(j,'v') for j in sorted((SITE,i))]for i in range(40) if i!=SITE})
    return out

def choose(dev,order):
    hs=candidates(order)
    pivot=dev.hits[name(ALL)]&dev.ok
    assert pivot.any()
    def retention(group):return int((dev.hits[name(group)]&pivot).sum())
    def best(rows):
        size=min(map(len,rows))
        return max([x for x in rows if len(x)==size],key=lambda t:dev.rank(name(t)))
    kept=[h for h in hs if retention(h)*10>=int(pivot.sum())*9]
    site=max([j for j,k in enumerate(dev.kinds) if j!=SITE and k!='linear_attention'],
             key=lambda j:dev.rank(f'plus{j}'))
    return {'selected':list(best(kept)), 'pair':list(best([h for h in hs if len(h)==2])), 'later':site}

def arms(choice,order):
    keep=tuple(choice['selected'])
    pair=tuple(choice['pair'])
    other=choice['later']
    out={'identity':{},'primary':{SITE:ALL},'original_pair':{SITE:order[:2]},'best_pair':{SITE:pair},
         'first_group':{SITE:KV[0]},'second_group':{SITE:KV[1]},'selected':{SITE:keep},
         'rest':{SITE:outside(keep)},'one_query':{SITE:keep},'later_queries':{SITE:keep},
         'second':{other:ALL},'both':{SITE:ALL,other:ALL},'both_selected':{SITE:keep,other:ALL}}
    for h in keep:out[f'drop{h}']={SITE:tuple(q for q in keep if q!=h)}
    return out

def phase_plans(arms):
    return {k:[[i,list(h)]for i,h in sorted(row.items())]for k,row in arms.items()}

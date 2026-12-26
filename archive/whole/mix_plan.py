"""Choices and arithmetic for the one-number-token interaction tests."""
import sys
import numpy as np
from scheme import ROOT,load,Local,selection

sys.path.insert(0,str(ROOT.parent/'circuit'))
from source_plan import rows,PARTS,PREFIXES

KEYS=('g41','g42')
READ=34
SITES=('M34',*(f'{u}{j}' for j in range(35,40) for u in 'AM'))
BITS={name:1<<j for j,name in enumerate(SITES)}
FULL=(1<<len(SITES))-1
BASE=('base','left_equation','right_equation','target','left','right','joint','sham')


def settings(key):
    assert key in KEYS
    dev=Local(load(key,'dev'))
    assert dev.select()['edge']==READ and dev.levels==40
    choice=selection(dev,Local(load(key,'heads')))[READ]
    assert choice['receiver']==READ
    return choice


def choose(ids,margins,goals):
    assert ids.shape==margins.shape==(len(goals),FULL+1)
    assert np.isfinite(margins).all()
    hit=ids==np.array(goals)[:,None]
    kept=(hit&hit[:,FULL:]).sum(0)
    mu=margins.astype(np.float64).mean(0)
    def order(k):return k.bit_count(),-float(mu[k]),k
    def smallest(p):
        lower=min(mu[FULL],mu[0]+p*(mu[FULL]-mu[0]))
        valid=np.flatnonzero((kept>=p*kept[FULL])&(mu>=lower))
        return min(map(int,valid),key=order)
    return dict(p90=smallest(.9),p95=smallest(.95),p99=smallest(.99),
                single=min(BITS.values(),key=order))


def plans(selected):
    trials={'full':('mask',FULL),'off':('mask',0)}
    for k,v in selected.items():trials[k]=('mask',v)
    for site,bit in BITS.items():
        trials['only_'+site]=('mask',bit)
        trials['omit_'+site]=('mask',FULL^bit)
        trials['stop_'+site]=('stop',site)
        trials['both_'+site]=('both',site)
    for k in ('base','left','right'):
        trials['hold_'+k]=('hold',k)
    for k in ('just','minus','stop'):
        trials[k+'_all']=(k,'all')
    for site in SITES:
        if site.startswith('M'):trials['minus_'+site]=('minus',site)
    return trials


def name(key,label):
    assert key in KEYS and label in PARTS
    return f'mixing_{key}_{label}'

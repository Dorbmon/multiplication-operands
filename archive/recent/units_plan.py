"""Paths for the common-hundreds units comparison, fixed by earlier scans."""
from panel import continuations
from scoring import Scores,load,rank_heads

KEYS = ('q25','q35s','q35m','q35b','g4','q4')
ROWS = continuations("test")
MODES = ('all','first','second','pair','rest')
ANCHORS = ['reference','target','clean','early','late','split']
CONTROLS = ['copy_late','copy_split','sham','sham_direct']
ROUTES = ['relay','direct','only','omit']
ADD = ['add_'+m for m in MODES]
BACK = ['back_'+m for m in MODES]
ARMS = ANCHORS+CONTROLS+ROUTES+ADD+BACK
TWIN = ['twin_late','twin_direct']
NAMES = ARMS+TWIN
EARLY = ['early','split','copy_split','direct','sham_direct','twin_direct',*BACK]
LATE = [k for k in NAMES if k not in ('reference','target','clean','early')]
TO_SPLIT = ['copy_split','relay']
TO_LATE = [k for k in LATE if k not in ('late','split',*TO_SPLIT)]
assert set(TO_SPLIT+TO_LATE)==set(NAMES)-set(ANCHORS)

def select(key):
    t=Scores(load(key+'_dev'))
    i=t.select()['edge']
    assert t.kinds[i]!='linear_attention'
    heads=rank_heads(t,Scores(load(key+'_heads')))[i]['order'][:2]
    f=load(key+'_cache_free')
    assert f['meta']==t.o['meta'] and f['read']==i
    assert f['pairs']==list(map(list,ROWS))
    return i,heads,t.o['heads'][i],t.o['meta']

def groups(heads,count):
    return [list(range(count)),heads[:1],heads[1:],heads,[j for j in range(count) if j not in heads],[]]

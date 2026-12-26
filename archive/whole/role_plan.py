"""Common task definitions for the two Granite follow-ups."""
import itertools
import sys
from scheme import ROOT,DEV,sample

sys.path.append(str(ROOT.parent/'generalization'))
from panel_shift import PREFIX,cases,fact

KEYS=('g41','g42')
OPS=('mul','add','sub')
LONG=('base','target','identity','sham','before','after','v','pair','held')
ALL=tuple(range(40))
M=(1,12)
P=(13,20)
FOUR=tuple(sorted(M+P))
GROUPS={'all':ALL,'M':M,'P':P,'four':FOUR,'other':tuple(i for i in ALL if i not in FOUR),
        'noM':tuple(i for i in ALL if i not in M),'noP':tuple(i for i in ALL if i not in P)}
for h in FOUR:
    GROUPS[str(h)]=(h,)
    GROUPS['no'+str(h)]=tuple(i for i in ALL if i!=h)


def panel():
    held={n for n,b,d in cases()}
    earlier={(n,min(b,d),max(b,d)) for n,b,d in sample('test')}
    out=[]
    for n in range(10,100):
        if n//10 in DEV or n in held:continue
        for b,d in itertools.combinations(range(1,10),2):
            if n*b<100 or n+d>=100 or n-d<10 or (n,b,d) in earlier:continue
            out.extend([[n,b,d],[n,d,b]])
    assert len(out)==946 and len({n for n,b,d in out})==31
    return out


def assignments():
    # A and V below always refer to the source of a change. The carrier
    # prompt stays fixed, as does the downstream network.
    jobs={'base':('none','all','',''),'sham':('native','none','','')}
    for key in ('all','M','P'):
        jobs['native_'+key]=('native',key,'','')
    for key in GROUPS:jobs[key]=('read',key,'own','own')
    for key in ('all','M','P','12','13'):
        for a,v in itertools.product(OPS,repeat=2):
            jobs[f'{key}_{a}_{v}']=('read',key,a,v)
        for mode in ('exchange','common','unit'):
            jobs[f'{mode}_{key}']=(mode,key,'own','own')
    for key in ('M','P'):
        jobs['pair_swap_'+key]=('pair_swap',key,'own','own')
    for task in OPS:
        for key in ('all','M','P'):
            for kind in ('literal','same'):
                jobs[f'{kind}_{key}_{task}']=(kind,key,'own',task)
    return jobs

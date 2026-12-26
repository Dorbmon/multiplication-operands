"""Match the length within an operation panel. Preserve every digit other than the leading 1."""
from itertools import combinations

from role_plan import (ROOT,DEV,OPS,KEYS,PREFIX,M,P,assignments,cases,
                       panel,sample,fact)

DESC={'mixed':0,'two':1,'three':2}
PREFERENCE={'mul':'M','add':'P','sub':'P'}
OPTIONS=('M','P','noM','noP','M_redirect','M_head','M_sum','P_redirect','P_head','P_sum')


def samples():
    held={n for n,b,d in cases()}
    earlier={(n,min(b,d),max(b,d)) for n,b,d in sample('test')}
    short=[]
    for n in range(10,100):
        if n//10 in DEV or n in held:continue
        for b,d in combinations(range(1,10),2):
            if n*d>=100 or n-d<10 or n+d>=100 or (n,b,d) in earlier:continue
            short.extend([[n,b,d],[n,d,b]])
    assert len(short)==172 and len({r[0] for r in short})==21
    assert sum(b>1 and d>1 for n,b,d in short)==84
    wide=[[n+100,b,d] for n,b,d in short]
    for width,group in enumerate((short,wide),2):
        for n,b,d in group:
            assert len(str(n))==width
            assert all(len(str(fact(k,n,x)[1]))==width for k in OPS for x in (b,d))
    return dict(mixed=panel(),two=short,three=wide)


def plans():
    keep=('base','sham','native_all','native_M','native_P','all','M','P','noM','noP',
          '1','12','13','20','four','other')
    original=assignments()
    out={k:original[k] for k in keep}
    for pair in ('M','P'):
        for mode in ('redirect','head','sum'):out[pair+'_'+mode]=(mode,pair,'own','own')
    assert len(out)==len(keep)+6 and all(k in out for k in OPTIONS)
    return out

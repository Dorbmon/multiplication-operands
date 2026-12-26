"""Change the arithmetic operation and one operand using independent sources."""
from plan import grid,directed,OPS
from switch_plan import predictions
from itertools import product

def quartet(n,b,d,a,c):
    return [predictions(n,v)[k]for k,v in [(a,b),(c,b),(a,d),(c,d)]]

def cases():
    rows=[]
    for n,b in grid('test'):
        allowed=[i for i in range(1,10)if(n,i)!=(67,5)]
        d=allowed[(allowed.index(b)+4)%len(allowed)]
        assert b!=d and n//10 not in (2,5,8)
        for a,c in directed():
            v=quartet(n,b,d,a,c)
            assert len(set(v))==4
            m,f=next((m,f)for m,f in product((24,86,58),range(1,10))
                  if f not in (b,d) and {predictions(m,f)[i] for i in (a,c)}.union([m*d]).isdisjoint(v))
            rows.append([n,b,d,a,c,m,f])
    return rows

def designs():
    out={}
    for source in ['match','foreign']:
        for op in (['none','M','heads']if source=='match'else ['none','M','heads','delta']):
            for right in ('none','M','pair'):
                if op==right=='none'and source=='foreign':continue
                out['_'.join([source,op,right])]=[source,op,right]
        for op in ['none','heads']:
            for h in ['seven','eight']:
                out['_'.join([source,op,h])]=[source,op,h]
        for name in ['seven','thirteen','sham']:
            out[source+'_'+name+'_none']=[source,name,'none']
    for right in ("none","pair"):
        out["foreign_hold_"+right]=["foreign","hold",right]
    return out

"""A fixed set of free generation tests of operator changes."""
from plan import directed,OPS
ALL=tuple(range(14))
PAIR=(7,8)
RELAY=(7,13)
def predictions(n,b):
    p=[n*b,n+b,n-b]
    assert min(p)>0
    return p
def trials():
    spec={'base':{},'target':dict(operator=(0,)),'A0':dict(switch='a'),'M0':dict(switch='m')}
    for key,mask in [('O7',(7,)),('O07',range(8)),('O016',range(17)),('except7',tuple(i for i in range(24)if i!=7))]:
        spec[key]=dict(operator=tuple(mask),fix=True)
    for j in (0,7,8,14,15,16,17):
        spec['R'+str(j)]=dict(right=tuple(range(j,24)))
        spec['r'+str(j)]=dict(right=(j,))
    for j in (14,15,16,17):
        spec['E'+str(j)]=dict(equals=(j,))
    spec['M0_R']=dict(switch='m',keep_right=tuple(range(1,24)))
    spec['M0_E']=dict(switch='m',keep_equals=tuple(range(1,24)))
    for site,pos,groups in [(7,'R',[(3,),ALL]),(14,'E',[(13,),RELAY,ALL]),(16,'E',[(7,),(8,),PAIR,ALL])]:
        for group in groups:
            name=str(site)+'_'+('all' if group==ALL else '-'.join(map(str,group)))
            a=dict(site=site,pos=pos,heads=group)
            spec['get'+name]=dict(a,kind='heads')
            spec['stop'+name]=dict(a,kind='heads',switch='m')
            if group==ALL or site==7:continue
            for k in (['k','v','kv'] if site==14 else ['q','k','v','qk','kv','qkv']):
                spec[k+name]=dict(a,kind=k)
            if site==16 and group==PAIR:
                spec['first'+name]=dict(a,kind='heads',first=True)
                spec['later'+name]=dict(a,kind='heads',later=True)
    return spec

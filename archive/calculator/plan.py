"""All domains and mask definitions for the upper-block reconstruction."""
import itertools

DEV=(2,5,8)
LAYERS=tuple(range(16,24))
POSITIONS=(-4,-3,-1)
HEADS=tuple(range(14))
EARLY=((11,),(0,8,10,11),(7,8))
PAIR=((11,),(10,),(7,8))
ALL=(HEADS,)*3
EMPTY=((),(),())

def grid(label):
    if label=='dev':
        return [[n,b]for n in range(10,100)if n//10 in DEV and n!=23 for b in range(1,10)]
    if label=='test':
        return [[n,b]for n in range(10,100)if n//10 not in DEV for b in range(1,10)if(n,b)!=(67,5)]
    if label=='background':
        return [[10*a+([0,1,2,4,5,6,7,8,9][b-1]if not i else (b+3*i)%10),b] for i,a in enumerate(DEV) for b in range(1,10)]
    raise ValueError(label)

def histories(size):
    return list(itertools.product(range(15,25),repeat=size))

def basic():
    plans={}
    for d in ['pair','digit','add']:
        for slot in ['history','token']:
            for view,where in [('all',LAYERS),('first',[16]),('other',LAYERS[1:])]:
                for item in ['k','v','kv']:
                    plans['_'.join([d,slot,view,item])]=dict(lookup=d,slots=slot,inputs={i:ALL for i in where},kind=item)
    for label,m in [('four',PAIR),('seven',EARLY),('restrict',(HEADS,HEADS,(7,8))),
                     ('left',(HEADS,HEADS,())),('right',((),(),(7,8))),('null',EMPTY)]:
        for mode in ['pair','digit']:
            plans[mode+'_'+label]=dict(lookup=mode,inputs={16:m},kind='v')
    return plans

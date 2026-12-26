"""Alternative two by five labelings, including the arithmetic one."""
from itertools import permutations,product
def partitions():
    evens=list(range(0,10,2))
    odds=[(e+5)%10 for e in evens]
    matching=[list(zip(evens,o)) for o in permutations(odds)]
    oriented=[[(e,o) if not f else (o,e) for (e,o),f in zip(matching[0],(0,*bits))]
              for bits in product((0,1),repeat=4)]
    assert matching[0]==oriented[0]
    return matching+oriented[1:]

def panel(side):
    excluded={(23,4),(67,5)}
    data=[]
    for n in range(10,100):
        if n//10 in (2,5,8):continue
        for b in range(1,10):
            if (n,b) in excluded or n*b<100:continue
            for x in range(1 if side=='right' else 0,10):
                m,d=(n,x) if side=='right' else (n//10*10+x,b)
                if (m,d) in excluded or m*d<100:continue
                if n*b%2==m*d%2 or n*b%5==m*d%5:continue
                data.append([n,b,m,d])
    return data

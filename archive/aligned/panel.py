"""Two differently factored donors for each full-width substitution."""
from collections import defaultdict,Counter
from itertools import combinations
import random

TRAIN_PRODUCTS={12,16,18,24,36}
TRAIN_TENS={2,5,8}
def bank():
    offers=defaultdict(list)
    for c in range(2,10):
        for d in range(2,10):
            if c*d>=10:offers[c*d].append((c,d))
    return {p:v for p,v in sorted(offers.items()) if len(v)>1}

def guesses(n,b,c,d):
    a,u=divmod(n,10)
    p=c*d
    return dict(P=10*p+u*b,M=n*d,both=(10*c+u)*d,left=(10*c+u)*b,base=n*b,
        prefix=10*p+u*b%10,anchor=10*p,isolated=p)

def panel(split):
    assert split in ('dev','test','seen')
    rng=random.Random(68123)
    out=[]
    for p,opts in bank().items():
        if (p in TRAIN_PRODUCTS)!=(split!='test'):continue
        g=[]
        for n in range(10,100):
            a,u=divmod(n,10)
            if (a in TRAIN_TENS)!=(split=='dev'):continue
            for b in range(2,10):
                if a*b<10 or b*u<10 or b*u%10==0:continue
                if (n,b) in [(23,4),(67,5)]:continue
                if a*b%10==p%10:continue
                if (10*p+u*b)//100==n*b//100:continue
                choices=[(c,d) for c,d in opts if len(set(guesses(n,b,c,d).values()))==8]
                good=list(combinations(choices,2))
                if split!='test':good=[(l,r) for l,r in good if l!=r[::-1]]
                if not good:continue
                g.append([n,b,p,*rng.choice(good)])
        out+=rng.sample(g,min(len(g),64))
    return out

if __name__=='__main__':
    for name in ['dev','test','seen']:
        z=panel(name)
        print(name,len(z),len(set((r[0],r[1]) for r in z)),len(set(r[0] for r in z)),Counter(r[2] for r in z))

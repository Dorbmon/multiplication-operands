"""Pure Python definition of the common panel. No model loads."""
import random
import itertools
DEV={2,5,8}
EXCLUDE={(23,4),(67,5)}
def sample(split):
    assert split in ('dev','test')
    rng=random.Random(20261212)
    pairs=[]
    for n in range(10,100):
        if (n//10 in DEV)!=(split=='dev'):continue
        options=[(n,b,d) for b,d in itertools.permutations(range(1,10),2)
                 if (n,b) not in EXCLUDE and (n,d) not in EXCLUDE
                 and min(n*b,n*d)>=100 and n*b//100!=n*d//100]
        pairs+=rng.sample(options,min(2 if split=='dev' else 4,len(options)))
    return pairs
if __name__=='__main__':
    for k in ['dev','test']:
        x=sample(k)
        print(k,len(x),len({n for n,b,d in x}),x[:3])

def rectangles():
    """Each of the three decimal columns must separate all four answers."""
    offered=[]
    for n,m in itertools.combinations(range(10,100),2):
        if n//10 in DEV or m//10 in DEV or n//10==m//10 or n%10==m%10:continue
        for b,d in itertools.combinations(range(2,10),2):
            if any(q in EXCLUDE for q in itertools.product([n,m],[b,d])):continue
            values=[n*b,m*b,n*d,m*d]
            if min(values)<100:continue
            if all(len({p//v%10 for p in values})==4 for v in (100,10,1)):offered.append([n,b,m,d])
    assert len(offered)==1118
    rng=random.Random(2037)
    selected=rng.sample(offered,200)
    for i,(n,b,m,d) in enumerate(selected):
        if i%2:n,m=m,n
        if (i//2)%2:b,d=d,b
        selected[i]=[n,b,m,d]
    return selected

def directions():
    """All 4 orientations, with the initially sampled rectangles marked."""
    tested={(tuple(sorted((n,m))),tuple(sorted((b,d)))) for n,b,m,d in rectangles()}
    triples=[]
    for n,m in itertools.combinations(range(10,100),2):
        if n//10 in DEV or m//10 in DEV or n//10==m//10 or n%10==m%10:continue
        for b,d in itertools.combinations(range(2,10),2):
            if any(q in EXCLUDE for q in itertools.product([n,m],[b,d])):continue
            values=[n*b,m*b,n*d,m*d]
            if min(values)<100 or any(len({a//v%10 for a in values})!=4 for v in [100,10,1]):continue
            seen=((n,m),(b,d)) in tested
            triples.extend([(p,u,q,w,seen) for p,q in [(n,m),(m,n)] for u,w in [(b,d),(d,b)]])
    assert len(triples)==4472 and sum(t[-1] for t in triples)==800
    return triples

def dev_rectangles():
    out=[]
    for n,m in itertools.combinations(range(10,100),2):
        if n//10 not in DEV or m//10 not in DEV or n//10==m//10 or n%10==m%10:continue
        for b,d in itertools.combinations(range(2,10),2):
            if any(q in EXCLUDE for q in itertools.product([n,m],[b,d])):continue
            values=[n*b,m*b,n*d,m*d]
            if min(values)<100 or any(len({a//v%10 for a in values})!=4 for v in [100,10,1]):continue
            out.append((n,b,m,d))
    assert len(out)==335
    rows=random.Random(705).sample(out,64)
    for i,(n,b,m,d) in enumerate(rows):
        if i%2:n,m=m,n
        if (i//2)%2:b,d=d,b
        rows[i]=[n,b,m,d]
    return rows

ALT_PREFIX='29*3=87\n51*6=306\n82*9=738\n'
def extra_rectangles():
    options=[a[:4] for a in directions() if not a[-1]]
    assert len(options)==3672
    groups=[options[j:j+4] for j in range(0,len(options),4)]
    random.Random(7192026).shuffle(groups)
    return [list(g[i%4]) for i,g in enumerate(groups)]

def continuations(split):
    """The hundreds digit is shared. Both trailing digits must change."""
    assert split in ('dev','test')
    out=[]
    for n in range(10,100):
        if (n//10 in DEV)!=(split=='dev'):continue
        for b,d in itertools.permutations(range(1,10),2):
            if (n,b) in EXCLUDE or (n,d) in EXCLUDE:continue
            x=n*b
            y=n*d
            if x//100==y//100>0 and x%10!=y%10 and x//10!=y//10:
                out.append((n,b,d))
    assert len(out)==(208 if split=='dev' else 300)
    return out

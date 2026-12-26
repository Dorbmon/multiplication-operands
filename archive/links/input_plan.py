"""A single digit table shared by three arithmetic operations."""
import random
import numpy as np
TASKS={'mul':('*',2,1),'add':('+',2,1),'sub':('-',2,1),'long':('*',3,1),'wide':('*',2,2)}
SIZES=(1,4,16,64,256,1024)

def calculate(op,n,b):
    if op=='+':return n+b
    if op=='-':return n-b
    assert op=='*'
    return n*b

def panel(name):
    op,w,h=TASKS[name]
    rng=random.Random(26211)
    left={n:n*10+rng.randrange(10) if w==3 else n for n in range(10,100)}
    right={b:b*10+rng.randrange(10) if h==2 else b for b in range(1,10)}
    def pair(n,b):return [left[n],right[b]]
    prompts=[pair(n,b)for n,b in [(23,4),(67,5)]]
    anchors=[pair(n,b)for n,b in [(24,5),(86,9)]]
    prefix=''.join(f'{n}{op}{b}={calculate(op,n,b)}\n'for n,b in prompts)
    rows=[pair(n,b)for n in range(10,100)if n//10 not in [2,5,8]for b in range(1,10) if (n,b)!=(67,5)]
    assert len(rows)==539 and len(set(map(tuple,rows)))==539 and not any(q in rows for q in prompts+anchors)
    steps=max(len(str(calculate(op,n,b))) for n,b in rows+anchors)+1
    return dict(rows=rows,op=op,w=w,h=h,anchors=anchors,prefix=prefix,steps=steps)

def channel_sets(width,count,order):
    p=list(map(int,order))
    rng=np.random.default_rng(7711)
    out={'chosen':p[:count],'other':p[count:],'all':p}
    for j in range(5):out['random'+str(j)]=rng.choice(width,count,replace=False).tolist()
    for size in SIZES:out['top'+str(size)]=p[:size]
    return out

"""Define the four-way separation of high contribution and carry."""
from itertools import product
def facts():
    return [(n,b) for n in range(10,100) for b in range(1,10)
            if n*b>=100 and (n,b) not in [(23,4),(67,5)]]

def split(f,axis='tens'):
    n,b=f
    if axis=='tens':return n//10 in [2,5,8]
    if axis=='units':return n%10 not in [0,3,6,9]
    if axis=='rhs':return b not in [3,6,8]
    a,u=divmod(n,10)
    if axis=='high':return (a+b)%3!=0
    if axis=='low':return (u+b)%3!=0
    if axis=='equation':return (a+u+b)%3!=0
    raise KeyError(axis)

def terms(n,b,offset=0):
    return (n//10-offset)*b, (n%10*b)//10+offset*b

def cases(is_dev,axis='tens'):
    rows=facts()
    indices=[i for i,x in enumerate(rows) if split(x,axis)==is_dev]
    result=[]
    for l,r in product(indices,repeat=2):
        n,b=rows[l]
        m,d=rows[r]
        if b==d or n//10==m//10 or n%10==m%10:continue
        t,k=terms(n,b)
        x,y=terms(m,d)
        pred=[t+k,x+k,t+y,x+y]
        if len(set(pred))!=4 or min(pred)//10!=max(pred)//10:continue
        result.append((l,r))
    return result

def six(f,g):
    t,k=terms(*f)
    y,w=terms(*g)
    h,j=terms(*f,1)
    r,s=terms(*g,1)
    return len({v%10 for v in (t+k,y+k,t+w,y+w,r+j,h+s)})==6

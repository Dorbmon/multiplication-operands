"""Pure selection functions for contextual stopping decisions."""
import numpy as np
from length_plan import specs,SITES,eligible,measures,ranking,examples,FIXED
ALL=specs('matched')
TOKENS=SITES['matched']
def scan():
    result={}
    for mask in range(64):
        result['bits'+str(mask)]=[(i,p)for i,p in ALL if mask&(1<<TOKENS.index(p))]
    for i in range(24):
        result['layer'+str(i)]=[s for s in ALL if s[0]==i]
    return result
def search(r,probe):
    n,b,m,d=np.array(r['rows']).T
    active=eligible(r)
    p=r['predictions']
    target=int(np.ceil(.9*active.sum()))
    def success(k):return int((active&measures(p[k],m*d)[0]).sum())
    block=[]
    winners=[]
    chosen=[]
    for j in range(6):
        arms={}
        for i in range(24):
            if i in block:continue
            x=[(a,u) for a,u in ALL if a in block+[i]]
            k='add'+str(j)+'_'+str(i)
            if j==0:k='layer'+str(i)
            else:probe(k,x)
            arms[k]=i
        best=ranking(r,arms)[0]
        block.append(arms[best])
        winners.append([best,success(best)])
        chosen=[s for s in ALL if s[0]in block]
        if success(best)>=target:break
    full=list(chosen)
    passed=success(best)>=target
    if passed:
        for j in range(len(full)):
            arms={}
            for i,(a,u)in enumerate(chosen):
                k='cut'+str(j)+'_'+str(a)+u
                pruned=chosen[:i]+chosen[i+1:]
                probe(k,pruned)
                arms[k]=pruned
            best=ranking(r,arms)[0]
            if success(best)<target:break
            chosen=arms[best]
            winners.append([best,success(best)])
    return dict(target=target,success=bool(passed),steps=winners,order=block,entries=chosen,prior=full,
                mlp=int(ranking(r,['mlp'+str(i)for i in range(24)])[0][3:]))

def test(choice):
    active=[tuple(a)for a in choice['entries']]
    grouped=[tuple(a)for a in choice['prior']]
    plans=dict(grouped=grouped,chosen=active,remaining=[s for s in ALL if s not in active])
    initial={s[0] for s in grouped}
    for j in sorted(initial):
        plans['minus'+str(j)]=[s for s in active if s[0]!=j]
    for x in TOKENS:
        plans['class'+x]=[s for s in active if s[1]==x]
        plans['without'+x]=[s for s in active if s[1]!=x]
    return plans

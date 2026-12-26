"""Change which multiplier the earlier residual skip brings to the block 16 read."""
from partition_plan import HERE,test,PROMPTS,BACKGROUND

EARLY=tuple(range(16))


def designs():
    # Select eligible early blocks, source for the right operand, and a
    # bit mask for the answer queries receiving the actual right change.
    jobs={'match':(EARLY,'requested',15),'fixed':((), 'requested',15)}
    for d in range(1,10):jobs[str(d)]=(EARLY,str(d),15)
    jobs['mean']=(EARLY,'mean',0)
    jobs['omit']=(EARLY,'omit',0)
    for t in range(8):jobs['time'+str(t)]=(EARLY,'timed',t)
    for i in (*EARLY,'pair'):
        s=(10,14) if i=='pair' else (i,)
        jobs['only'+str(i)]=(s,'requested',15)
        jobs['drop'+str(i)]=(tuple(k for k in EARLY if k not in s),'requested',15)
    return jobs


def plan_batches(maximum):
    """Limit the number of lower streams in one run. Never mix questions."""
    pack=[]
    load=0
    for k,(depth,source,mask) in designs().items():
        need=10 if source in ('mean','omit','timed') else 2
        assert need<=maximum
        if need+load>maximum:
            yield pack
            pack=[]
            load=0
        pack.append(k)
        load+=need
    if pack:yield pack


def streams(cases):
    """Allocate a separate fixed query and one or nine skips per generation."""
    owners,lower,override,groups=[],[],[],[]
    for j,name in enumerate(cases):
        depth,source,times=designs()[name]
        fixed=len(owners)
        owners.append(j)
        lower.append(((),(),(),False))
        many=source in ('omit','mean','timed')
        choices=range(1,10) if many else [int(source) if source.isdigit() else 0]
        for candidate in choices:
            if candidate:override.append((len(owners),candidate))
            owners.append(j)
            lower.append((EARLY,(),depth,False))
        groups.append((fixed,source,times))
    return owners,lower,override,groups

"""Four sources for the answer skip, queries and answer memory at block 16."""
from partition_plan import HERE,test,BACKGROUND,MODES,PROMPTS

READS={'pair':(7,8),'four':(7,8,10,11),'five':(0,7,8,10,11)}
HEADS={f'H{h}':(h,) for h in range(14)}|READS
LOW=tuple(range(16))
SITES=('Left skip','Right skip','Left query','Right query','Left memory','Right memory')


def designs():
    # Every signature is (eligible blocks before 16, skip, queries, memory).
    # Bit 0 in each state means left, bit 1 right.
    jobs={str(i):(LOW,i&3,((i>>2&3),)*14,i>>4) for i in range(64)}
    for name,hs in HEADS.items():
        keep=tuple(3 if h in hs else 0 for h in range(14))
        drop=tuple(3-q for q in keep)
        jobs['give'+name]=(LOW,0,keep,0)
        jobs['drop'+name]=(LOW,3,drop,3)
        jobs['keep'+name]=(LOW,3,keep,3)
        jobs['rest'+name]=(LOW,0,drop,0)
    for b in (10,14):
        for i in range(8):
            jobs[f'b{b}m{i}']=((b,),3*(i&1),(3*(i>>1&1),)*14,3*(i>>2))
    return jobs


def dependencies(cases):
    # Only branches used within an arm can share a generated history.
    lower,owners,skip,q,memory=[],[],[],[],[]
    for j,(blocks,x,h,y) in enumerate(cases):
        required=sorted({x,y,*h})
        index={z:len(lower)+i for i,z in enumerate(required)}
        owners.extend([j]*len(required))
        lower.extend((blocks if z&1 else (),(),blocks if z&2 else (),False) for z in required)
        skip.append(index[x])
        q.append([index[z] for z in h])
        memory.append(index[y])
    return lower,owners,skip,q,memory


def references():
    return {'0':'18','21':'19','42':'26','63':'27',
            **{f'b{b}m0':'18' for b in (10,14)},
            **{f'b{b}m7':f'give{b}' for b in (10,14)}}

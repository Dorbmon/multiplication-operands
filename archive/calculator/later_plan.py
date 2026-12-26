"""Selection of live attention heads and MLPs after the operand read."""
from plan import LAYERS
from compact_plan import hits
LATE=tuple((i,h) for i in LAYERS[1:]for h in range(14))
TRIO=((22,0),(22,4),(22,6))

def name(k):return f'H{k[0]}_{k[1]}'
def layers(mask):return tuple(i for j,i in enumerate(LAYERS)if mask&(1<<j))

def head_search(rows,base,initial,read):
    ref=hits(rows,base)
    def score(v):
        z=hits(rows,v)
        return len(z&ref),len(z)
    place=score(initial)
    chosen=[]
    path=[]
    while place[0]*10<len(ref)*9 and len(chosen)<12:
        scores={v:score(read(len(chosen),name(v),tuple(chosen+[v])))for v in LATE if v not in chosen}
        best=max(scores,key=scores.get)
        place=scores[best]
        path.append([*best,*place])
        chosen.append(best)
    return tuple(chosen),path

def mlp_search(rows,results):
    ref=hits(rows,results[255])
    def score(mask):
        z=hits(rows,results[mask])
        return len(z&ref),len(z)
    stats=[score(i)for i in range(256)]
    allowed=[i for i in range(256)if stats[i][0]*10>=len(ref)*9]
    best=max(allowed,key=lambda i:(-i.bit_count(),*stats[i]))
    return best,stats

def tests(chosen,best):
    def plan(heads,mask=255,mode='history'):return dict(heads=heads,active=layers(mask),mode=mode)
    out={'all':plan(LATE),'none':plan(()),'trio':plan(TRIO),'22':plan(tuple(x for x in LATE if x[0]==22)),
         'heads':plan(chosen),'selected':plan(chosen,best),'rest':plan(tuple(h for h in LATE if h not in chosen)),
         'skip':plan(chosen,0),'only20':plan(chosen,16),'selected_none':plan((),best)}
    for h in chosen:
        out['omit_'+name(h)]=plan(tuple(x for x in chosen if x!=h),best)
    for i in LAYERS:
        out['all_minus'+str(i)]=plan(chosen,255-(1<<(i-16)))
        if i in layers(best):out['omit_m'+str(i)]=plan(chosen,best-(1<<(i-16)))
    for tag in ('token','average'):
        out[tag]=plan(chosen,best,tag)
        out['heads_'+tag]=plan(chosen,255,tag)
    return out

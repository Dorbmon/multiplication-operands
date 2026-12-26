"""Coefficient-free backward search of later heads and the fixed verification grid."""
from later_plan import LATE,TRIO,LAYERS,name
from compact_plan import hits
NEW="87*3=261\n21*4=84\n58*6=348\n"

def group(mask):return tuple((i,h)for i,h in LATE if mask&(1<<(i-17)))

def search(rows,allsets,call):
    reference=hits(rows,allsets[127])
    def score(pred):
        x=hits(rows,pred)
        return len(x&reference),len(x)
    def pass_percent(s,rate):return s[0]*100>=len(reference)*rate
    summaries=[score(t) for t in allsets]
    allowed=[i for i,s in enumerate(summaries)if pass_percent(s,95)]
    pick=max(allowed,key=lambda i:(-i.bit_count(),*summaries[i]))
    current=group(pick)
    path=[]
    while current:
        alternatives={q:tuple(x for x in current if x!=q)for q in current}
        scores={k:score(call(len(path),name(k),v))for k,v in alternatives.items()}
        best=max(scores,key=scores.get)
        path.append([*best,*scores[best]])
        if not pass_percent(scores[best],90):break
        current=alternatives[best]
    return pick,current,path,summaries

def verify(selected,pick):
    tests={'all':dict(heads=LATE),'start':dict(heads=group(pick)),'chosen':dict(heads=selected),
        'rest':dict(heads=tuple(h for h in LATE if h not in selected)),'none':dict(heads=()),
        'trio':dict(heads=TRIO),'constant':dict(heads=selected,mode='average'),
        'token':dict(heads=selected,mode='token',slots='token'),
        'no_MLP':dict(heads=selected,active=[]),'one_MLP':dict(heads=selected,active=[20])}
    for i in LAYERS:tests[f'omitM{i}']=dict(heads=selected,active=[j for j in LAYERS if j!=i])
    for q in selected:tests['omit'+name(q)]=dict(heads=tuple(h for h in selected if h!=q))
    return tests

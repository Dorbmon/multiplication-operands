"""One backward greedy search with fixed tie breaks."""
from plan import ALL,HEADS,EMPTY
def remove(group,j,h):
    return tuple(tuple(i for i in s if j!=k or i!=h)for k,s in enumerate(group))
def alternatives(group):
    return {str(j)+'_'+str(h):remove(group,j,h)for j,s in enumerate(group)for h in s}
def outside(group):
    return tuple(tuple(i for i in HEADS if i not in s)for s in group)
def compact(sets):
    out={'full':dict(inputs={16:ALL})}
    for label,g in sets.items():
        out[label]=dict(inputs={16:g})
        out[label+'_rest']=dict(inputs={16:outside(g)})
        for name in ['k','v']:out[label+'_'+name]=dict(inputs={16:g},kind=name)
        for name in ['digit','add']:out[label+'_'+name]=dict(inputs={16:g},lookup=name)
        out[label+'_token']=dict(inputs={16:g},slots='token')
        for key,v in alternatives(g).items():out[label+'_omit'+key]=dict(inputs={16:v})
    return out
def hits(rows,tokens):
    answers=[[15+int(i)for i in str(n*b)]+[198]for n,b in rows]
    return {j for j,(answer,pred) in enumerate(zip(answers,tokens))if pred[:len(answer)]==answer}

def search(rows,base,call):
    ok=hits(rows,base)
    current=ALL
    keep={'r95':ALL,'r90':ALL}
    history=[]
    while any(current):
        choices=alternatives(current)
        def score(k):
            d=hits(rows,call(len(history),k,choices[k]))
            return len(d&ok),len(d)
        scores={k:score(k)for k in choices}
        choice=max(scores,key=scores.get)
        current=choices[choice]
        retained,total=scores[choice]
        history.append(dict(choice=choice,kept=retained,correct=total,group=current))
        if retained*100>=len(ok)*95:keep['r95']=current
        if retained*100>=len(ok)*90:keep['r90']=current
        else:break
    return keep,history

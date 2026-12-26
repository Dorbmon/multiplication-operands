"""Score the requested product and the competing one, through the newline."""
import json
import sys

import numpy as np

from access_report import load,readout,count
from conflict_plan import HERE,PROMPTS,BACKGROUND,test,designs,streams,plan_batches,EARLY
from chain_report import label,seq,GOALS


def table(name,body):
    text=''.join(' & '.join(map(str,l))+r' \\'+'\n' for l in body)
    (HERE.parent/'tables'/('conflict_'+name+'.tex')).write_text(text)


def verify(width):
    plan=designs()
    all_batches=list(plan_batches(width))
    assert [k for batch in all_batches for k in batch]==list(plan)
    for batch in all_batches:
        owner,source,over,group=streams(batch)
        extra=dict(over)
        assert len(owner)==len(source)<=width and len(over)==len(extra)
        for j,key in enumerate(batch):
            i,entry,mask=group[j]
            depth,right,t=plan[key]
            assert (entry,mask)==(right,t)
            inds=[q for q,s in enumerate(owner) if s==j]
            assert inds[0]==i and source[i]==((),(),(),False) and i not in extra
            assert all(source[q]==(EARLY,(),depth,False) for q in inds[1:])
            candidates=[extra.get(q) for q in inds[1:]]
            if entry.isdigit():assert candidates==[int(entry)]
            elif entry=='requested':assert candidates==[None]
            else:assert candidates==list(range(1,10))


def parse(ids):
    """Accept canonical one-token digits followed by the newline. -1 marks failure."""
    out=np.full(ids.shape[:-1],-1,dtype=int)
    for k in range(1,4):
        x=ids[...,:k]-15
        ok=(x[...,0]>0)&((x>=0)&(x<10)).all(-1)&(ids[...,k]==198)
        out[ok]=x[ok]@(10**np.arange(k-1,-1,-1))
    return out


def bootstrap(n,match,other):
    _,idx=np.unique(n,return_inverse=True)
    idx=idx.reshape(-1)
    c=np.bincount(idx)
    delta=np.bincount(idx,weights=match.astype(float)-other)
    sample=np.random.default_rng(76486).integers(len(c),size=(10000,len(c)))
    est=delta[sample].sum(1)/c[sample].sum(1)
    return [100*delta.sum()/len(n),*(100*np.quantile(est,[.025,.975])).tolist()]


def analyze(tag):
    raw=load('conflict',tag)
    verify(raw['width'])
    names=list(designs())
    assert list(raw['plans'])==names and raw['plans']==json.loads(json.dumps(designs()))
    earlier=load('access',tag)
    assert list(earlier['plans'])[:4]==list('0123')
    n,b=np.asarray(test()).T
    assert [label(int(v)) for v in n*b]==GOALS
    m=(n*b)[:,None]
    pos=np.arange(len(n))
    j=names.index
    cand=[j(str(d)) for d in range(1,10)]
    right=np.arange(1,10)[None]
    conflict=(right!=b[:,None])
    hit,early,other,given=[],[],[],[]
    status=dict(checks={},counts={},multiplier={},conflict={},effects={},errors={})
    index={}
    for t,(back,(_,fixed)) in enumerate(BACKGROUND.items()):
        parts=[p[back] for p in raw['parts']]
        assert [len(p['ids']) for p in parts]==[min(raw['bs'],539-i) for i in range(0,539,raw['bs'])]
        obs=readout(parts)
        assert obs.shape==(539,len(names),4)
        ref=readout([p[back]['token'] for p in earlier['parts']])
        checks=status['checks'][back]={}
        for key,x,y in [('match',obs[:,j('match')],ref[:,3]),('fixed',obs[:,j('fixed')],ref[:,1]),
                        ('matched',obs[:,j('match')],obs[pos,np.array(cand)[b-1]]),
                        ('background',obs[:,j('fixed')],obs[:,j(str(fixed))]),
                        ('time0',obs[:,j('time0')],obs[:,j('mean')])]:
            checks[key]=dict(four=count((x!=y).any(-1)),parsed=count(parse(x)!=parse(y)))
        decoded=parse(obs)
        correct=decoded==m
        assert all((seq(y)==GOALS[r])==correct[r,k] for r,x in enumerate(obs.tolist()) for k,y in enumerate(x))
        hit.append(correct)
        z=decoded[:,cand]
        own=z==n[:,None]*right
        remaining=(z>0)&(z<=9*n[:,None])&(z%n[:,None]==0)&(z!=m)&~own
        early.append(own)
        other.append(remaining)
        given.append(z)
        # Keep the raw token IDs in the source file. Record the location of
        # every competing-digit mistake and the decoded digits if numeric.
        index[back]=[[int(r),int(c+1),int(z[r,c])] for r,c in np.argwhere(conflict&(z!=m))]
        summaries=status['errors'][back]={}
        for k,i in enumerate(('units','tens','hundreds')):
            good=conflict&(z!=m)&(z>=10**k)
            same_b=good&(m>=10**k)&(z//10**k%10==m//10**k%10)
            same_c=good&(n[:,None]*right>=10**k)&(z//10**k%10==n[:,None]*right//10**k%10)
            summaries[i]=[count(good),count(same_b),count(same_c),count(same_b&same_c)]
        summaries['invalid']=count(conflict&(z<0))
    for series in (hit,early,other):series.append(series[0]&series[1])
    # For a shared third product the two backgrounds must agree.
    other[2]&=given[0]==given[1]
    for w,key in enumerate((*BACKGROUND,'both')):
        a=hit[w]
        match=a[:,j('match')]
        asked=a[:,cand]
        values=status['counts'][key]={}
        for c,name in enumerate(names):
            d=a[:,c]
            values[name]=dict(exact=count(d),gain=count(d&~match),loss=count(~d&match))
        u=status['multiplier'][key]={}
        for i in range(10):
            rows=(b==i) if i else b>0
            filt=conflict&rows[:,None]
            u[str(i)]=[count(rows),count(match&rows),count(asked&filt),count(early[w]&filt),
                       count(other[w]&filt),*[count(a[:,j(k)]&rows) for k in ('mean','omit','fixed')]]
            assert sum(u[str(i)][2:5])<=count(filt)
        status['conflict'][key]=[[count((b==v)&asked[:,c]) for c in range(9)] for v in range(1,10)]
        status['effects'][key]={k:bootstrap(n,match,v) for k,v in [
            ('other',(conflict&asked).sum(1)/8),('mean',a[:,j('mean')]),('omit',a[:,j('omit')]),
            ('fixed',a[:,j('fixed')])]}
    # Exploratory stratification prompted by the distribution of the few
    # early-digit hits. Compare the same n,b with no 1 in either slot.
    hard=b>1
    subset=hard[:,None]&conflict&(right>1)
    assert (subset.sum(1)==7*hard).all()
    challenge={}
    for k,w in enumerate((*BACKGROUND,'both')):
        on=hit[k][:,cand]
        match=hit[k][:,j('match')]
        before=early[k]&conflict
        challenge[w]=dict(cases=count(hard),match=count(match&hard),
              mean=count(hit[k][:,j('mean')]&hard),fixed=count(hit[k][:,j('fixed')]&hard),
              correct=count(on&subset),earlier=count(before&subset),
              right_one=count(before&(b[:,None]==1)),early_one=count(before&(right==1)),
              c_one=count(on&hard[:,None]&(right==1)),
              effect=bootstrap(n[hard],match[hard],((on&subset).sum(1)/7)[hard]))
        assert sum(challenge[w][z] for z in ('earlier','right_one','early_one'))==count(before)
    status['without_one']=challenge
    status['examples']=[[a,v,c,*[int(y[test().index([a,v]),c-1]) for y in given],
                         *[int(y[test().index([a,v]),v-1]) for y in given]]
                        for a,v,c in [(70,7,1),(18,1,2),(14,2,4)]]
    status['mistakes']=index
    return status


def main(partial=False):
    results={}
    summary,by_b,effects,checks,errors,steps,depth,grid=[],[],[],[],[],[],[],[]
    for tag in PROMPTS:
        if partial and not (HERE/'data'/f'conflict_{tag}.json.gz').exists():continue
        out=results[tag]=analyze(tag)
        start=tag.capitalize()
        for key,d in out['multiplier'].items():
            summary.append([start,key,*d['0']])
            print(tag,key,d['0'])
            for k,v in out['effects'][key].items():effects.append([start,key,k,*[f'{q:.1f}' for q in v]])
            if key!='both':
                c=out['checks'][key]
                checks.append([start,key,*[v['four'] for v in c.values()],sum(v['parsed'] for v in c.values())])
                x=out['errors'][key]
                errors.extend([start,key,z,*x[z],x['invalid']] for z in ('hundreds','tens','units'))
                continue
            for digit in range(1,10):
                by_b.append([start,digit,*d[str(digit)]])
                grid.append([start,digit,*out['conflict'][key][digit-1]])
        def scores(k):return [v[k]['exact'] for v in out['counts'].values()]
        def change(k):return [out['counts']['both'][k][w] for w in ('gain','loss')]
        for k in ('match','fixed','mean','omit',*[f'time{j}' for j in range(8)]):
            name=''.join(str(j+1) if int(k[-1])>>j&1 else '-' for j in range(3)) if k.startswith('time') else k
            steps.append([start,r'\texttt{'+name+'}',*scores(k),*change(k)])
        for i in (*EARLY,'pair'):
            depth.append([start,i,*[y for k in ('only'+str(i),'drop'+str(i)) for y in (*scores(k),*change(k))]])
        print(tag,'checks',checks[-2:])
    one=[]
    for tag,d in results.items():
        print(tag,d['without_one']['both'],d['examples'])
        for back,s in d['without_one'].items():
            one.append([tag.capitalize(),back,*[s[k] for k in ('cases','match','correct','earlier',
                   'right_one','early_one','c_one','mean','fixed')],*[f'{x:.1f}' for x in s['effect']]])
    for k,v in [('one',one),('summary',summary),('digit',by_b),('effects',effects),('checks',checks),('errors',errors),
                ('time',steps),('depth',depth),('grid',grid)]:table(k,v)
    (HERE/'conflict.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main('--partial' in sys.argv)

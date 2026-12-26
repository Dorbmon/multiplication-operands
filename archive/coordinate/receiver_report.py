"""Check the isolated three-head computation, sign control and response curve."""
import gzip,json
import numpy as np
from plan import ROOT,DATA,CONTROL
from receiver_plan import READ
from receiver_plan import STEPS,OMIT,pick,names,rows,target

def count(x):return int(np.count_nonzero(x))

def check(t,tag,kind):
    r=rows(kind)
    assert t['rows']==list(map(list,r))and t['tag']==tag and t['kind']==kind
    assert t['plans']==names(kind)
    assert t['prefix']==json.load(gzip.open(DATA/(tag+'.json.gz')))['prefix']
    ids={k:np.asarray(v)for k,v in t['ids'].items()}
    scores={k:np.asarray(v)for k,v in t['logits'].items()}
    assert set(ids)==set(t['plans']) and set(scores)==set(ids)-{'clean','target'}
    assert all(x.shape==(len(r),10)and np.isfinite(x).all()for x in scores.values())
    assert all(x.shape==(len(r),4)and x.min()>=0 for x in ids.values())
    assert np.array_equal(ids['clean'],ids['sham'])
    for key,x in scores.items():
        y=ids[key]
        assert np.array_equal(y[:,0],ids['clean'][:,0])
        digit=(y[:,1]>=15)&(y[:,1]<25)
        assert np.array_equal(x[digit].argmax(1)+15,y[digit,1])
    return ids,scores

def ordinary(o,tag):
    ids,logits=check(o,tag,'native')
    n,b=np.asarray(rows('native')).T
    answer=target(n*b)
    h=(n*b//10)%10
    ok=(ids['clean']==answer).all(1)
    near=ok&(h>=1)&(h<=8)
    out=dict(n=count(ok),all=len(ok),near=count(near),scores={},curves={})
    for k,y in ids.items():
        clean=(y==answer).all(1)
        out['scores'][k]=dict(correct=count(ok&clean),tens=count(ok&(y[:,1]==answer[:,1])),
                            raw=count(clean),same=count((ids['clean']==y).all(1)))
    for key in ['p','first','value','high','carry','pc1']+['random'+str(j)for j in CONTROL]:
        for scale in STEPS if key=='p'else [50]:
            a,b=[key+str(sign*scale)for sign in (-1,1)]
            difference=logits[b]-logits[a]
            grid=np.arange(10)-4.5
            slope=difference@grid/(grid@grid)
            def compare(x,valid):
                values=x[valid].ravel()
                return dict(pos=count(values>0),zero=count(values==0),n=len(values),
                           mean=float(values.mean()),median=float(np.median(values)),
                           rate=float(((values>0)+.5*(values==0)).mean()))
            i,j=np.triu_indices(10,1)
            contrasts=difference[:,j]-difference[:,i]
            u,v=ids[a][:,1],ids[b][:,1]
            both_digits=ok&(u>=15)&(u<25)&(v>=15)&(v<25)
            test=out['curves'][key+str(scale)]=dict(slope=compare(slope,ok),raw=compare(slope,n>0),
                   relative=compare(contrasts,ok),up=count(both_digits&(v>u)),down=count(both_digits&(v<u)),
                   stay=count(both_digits&(v==u)),digits=count(both_digits))
            if scale==10:
                minus=answer.copy()
                plus=answer.copy()
                minus[:,1]-=1
                plus[:,1]+=1
                test.update(pair=count(near&(u==minus[:,1])&(v==plus[:,1])),
                     whole=count(near&(ids[a]==minus).all(1)&(ids[b]==plus).all(1)))
    return out

def transfer(o,tag):
    ids,_=check(o,tag,'test')
    n,b,d=np.array(rows('test')).T
    base=target(n*b)
    goal=target(n*d)
    hit={k:(y==goal).all(1)for k,y in ids.items()}
    ok=(ids['clean']==base).all(1)&hit['target']
    s=np.array(o['amount'])
    assert s.shape==n.shape and np.isfinite(s).all()
    units=n*(d-b)
    out=dict(n=count(ok),N=len(n),left=len(set(n[ok])),
        sign=count(ok&(s*units>0)),corr=float(np.corrcoef(s[ok],units[ok])[0,1]),
        abs_corr=float(np.corrcoef(abs(s[ok]),abs(units[ok]))[0,1]),
        mae=float(abs(s-units)[ok].mean()),scores={},comparisons={})
    for key,v in hit.items():
        a=ids[key]
        out['scores'][key]=dict(hit=count(ok&v),raw=count(v),tens=count(ok&(a[:,1]==goal[:,1])),
               base=count(ok&(a==base).all(1)),lost=count(ok&hit['coord']&~v),gain=count(ok&~hit['coord']&v))
    names,group=np.unique(n[ok],return_inverse=True)
    sizes=np.bincount(group)
    weights=np.random.default_rng(245713).multinomial(len(names),np.ones(len(names))/len(names),10000)
    for a,z in [('coord','right'),('graph','coord'),('coord','sign'),('digit','coord'),
                ('absolute','mean'),('absolute','preserve'),('coord','omit20'),('coord','omit21')]:
        delta=hit[a].astype(int)-hit[z].astype(int)
        sums=np.bincount(group,weights=delta[ok])
        out['comparisons'][a+'-'+z]=dict(gained=count(ok&(delta>0)),lost=count(ok&(delta<0)),
          positive=count(sums>0),negative=count(sums<0),interval=np.quantile((weights@sums)/(weights@sizes),[.025,.975]).tolist())
    return out

def evaluate(table):
    d=json.load(gzip.open(DATA/'receiver.json.gz'))
    q=json.load(gzip.open(DATA/'original.json.gz'))
    assert q['meta']==d['meta'] and d['edges']==q['edges']and d['bs']==100 and d['heads']==list(READ)
    a=d['groups']['original_dev']
    check(a,'original','dev')
    assert a['selection']is None
    top=pick(a)
    out=dict(choice=top,pairs={},native={})
    for tag in ('original','new'):
        x,y=[d['groups'][tag+'_'+k]for k in ('test','native')]
        assert x['selection']==y['selection']==top
        out['pairs'][tag]=transfer(x,tag)
        out['native'][tag]=ordinary(y,tag)
    labels=dict(right='R only',graph='All changes',coord='Coordinate',drop='Rest',minus='Negative',
          sign='Graph sign',digit='Input sign',wrong_sign='Wrong sign',size='Input sign and size',
          true='Oracle',negative='Negative oracle',mean='Mean',absolute='Absolute',preserve='Original',
          absolute_PC='Absolute PC1',without='No R',alternate_slope='Common slope',only20='Pair and M20',
          K='Key',V='Value',rest='Other heads',all='All heads')
    for j in READ:
        labels['head'+str(j)]='H'+str(j)
        labels['without'+str(j)]='No H'+str(j)
    for j in OMIT:labels['omit'+str(j)]='Cut '+('H'if j<16 else 'M')+str(j)
    table('isolated',[[name,*[e['scores'][k][r]for e in out['pairs'].values()
              for r in ['tens','hit','raw','lost','gain']]]for k,name in labels.items()])
    groups={'clean':'Intact','overall':'Overall mean','mean':'Mean','projected':'Coordinate',
              'omit':'Rest','reverse':'Negative','pc1':'PC1','pc4':'PC4','high':'High','low':'Low'}
    table('native',[[name,*[e['scores'][k][r]for e in out['native'].values()for r in ['tens','correct','raw']]]
              for k,name in groups.items()])
    curves=[]
    for k in out['native']['original']['curves']:
        import re
        m=re.fullmatch(r'(p|first|value|high|carry|pc1|random[0-4])(10|25|50|75|100)',k)
        label,scale=m.groups()
        name={'p':'Product','first':'Key','value':'Value','pc1':'PC1','high':'High','carry':'Carry'}.get(label,label.replace('random','Random '))
        row=[name,scale]
        for e in out['native'].values():
            u=e['curves'][k]
            row+=[u['slope']['pos'],f"{u['slope']['mean']:.3f}",f"{u['relative']['rate']:.3f}",
                     *[u[r]for r in ('up','down','stay')]]
        curves.append(row)
    table('curve',curves)
    (ROOT/'receiver.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    return out

"""Offline scoring for the block-16 study. No model, tokenizer, or GPU required."""
from __future__ import annotations
import gzip
import json
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
sys.path.insert(0,str(ROOT.parent/'extension'))
from report import check,read,value
DEV={2,5,8}
DEMO={(23,4),(67,5)}
GRID=[(n,b) for n in range(10,100) for b in range(1,10)]
TEST=[(n,b) for n,b in GRID if n//10 not in DEV and (n,b) not in DEMO]
TRAIN=[(n,b) for n,b in GRID if n//10 in DEV and n!=23]
REV='060db6499f32faf8b98477b0a26969ef7d8b9987'
def triples(split='test',short=False):
    return [(n,b,d) for n,b in GRID if (n//10 in DEV)==(split=='dev')
            for d in range(1,10) if d!=b and (n,b) not in DEMO and (n,d) not in DEMO
            and (min(n*b,n*d)<100)==short]

@lru_cache(maxsize=5)
def load(name):
    with gzip.open(DATA/(name+'.json.gz')) as src:out=json.load(src)
    if 'meta' in out:
        assert out['meta']['revision']==REV and out['meta']['model']=='Qwen/Qwen2.5-0.5B'
    return out
def integer(ids):
    """Only a nonempty run of digit tokens immediately followed by newline counts."""
    x=0
    for j,k in enumerate(ids):
        if k==198 and j:return x
        if k<15 or k>24:return -1
        x=10*x+k-15
    return -1
def parse(rows):
    y=np.asarray(rows,dtype=np.int64)
    assert y.ndim==2 and y.shape[1] in [4,5]
    assert np.all((y>=0)&(y<151936))
    # Keep the integer rule of the scan and verify that no valid multi-digit
    # answer with leading zero could inflate a match with a shorter answer.
    values=np.fromiter(map(integer,rows),dtype=np.int64,count=len(rows))
    assert not np.any((values>0)&(y[:,0]==15))
    return values
def fraction(k,n):
    return float(k/n) if n else None
def count(mask):return int(np.count_nonzero(mask))
def bins(mask,**events):return {k:count(mask&v) for k,v in events.items()}
def eligible(mask,n):
    return {'total':len(mask),'n':count(mask),'multiplicands':len(np.unique(n[mask]))}
def lead(t):return np.where(t<100,t//10,t//100)

def contrast(a,b,mask,n):
    """Paired sensitivity to reweighting entire left operands.

    Every recipient contributes all its directions together. The panels
    exhaust a finite domain, so resampling is descriptive, not a sampling CI.
    """
    labels,ix=np.unique(n[mask],return_inverse=True)
    num=np.bincount(ix,weights=(a.astype(int)-b.astype(int))[mask])
    den=np.bincount(ix)
    draw=np.random.default_rng(716).integers(len(labels),size=(10000,len(labels)))
    reps=num[draw].sum(1)/den[draw].sum(1)
    by_tens=[num[labels//10==k].sum()/den[labels//10==k].sum() for k in sorted(set(labels//10))]
    return dict(eligible=count(mask),clusters=len(labels),difference=fraction(num.sum(),den.sum()),
                gain=count(a&~b&mask),loss=count(~a&b&mask),both=count(a&b&mask),
                macro=float(np.mean(num/den)),resampled=np.quantile(reps,[.025,.975]).tolist(),
                by_tens=by_tens)

def paired(ids,cs,valid):
    n,b=np.array([c['base'] for c in cs]).T
    right=np.array([[d for _,d in c['donors']] for c in cs])
    u=n%10
    p=np.array([c['partial'] for c in cs])
    assert np.all(p==10*np.prod([c['donors'][0] for c in cs],axis=1)+u*b)
    targets={'M':n[:,None]*right,'P':p[:,None],'B':(n*b)[:,None]}
    all_hits={}
    rows={}
    for k,arr in ids.items():
        y=parse(arr).reshape(len(cs),2)
        hits={name:np.all(y==t,1) for name,t in targets.items()}
        all_hits[k]=hits['M']
        rows[k]=dict(**bins(valid,**hits),invalid=count((y<0)&valid[:,None]),
                     single=count((y==targets['M'])&valid[:,None]),
                     raw_M=count(hits['M']),raw_P=count(hits['P']))
    return rows,all_hits,n

def boundary():
    data=load('boundary')
    old=read('0_mul')
    trace=read('gpu_trace')
    cases=old['cases']
    assert cases==data['cases']
    valid=np.zeros(len(cases),bool)
    valid[check(old)]=True
    for i,c in enumerate(cases):
        for j,f in enumerate(['base','local']):
            valid[i]&=all(value(row)==np.prod(c[f]) for row in trace['clean'][j][2*i:2*i+2])
    for site in ['clean','15','16']:
        ref=trace['clean'] if site=='clean' else trace['scan'][site]
        assert data['arms'][site]==[r['ids'] for r in ref[0]]
    for k in ['identity','zero']:assert data['arms'][k]==data['arms']['clean']
    result,hits,n=paired(data['arms'],cases,valid)
    out=dict(**eligible(valid,n),arms=result,changes={})
    for name in ['restore_7_all','restore_8_all','restore_78_all','restore_other_all','delayA_v78','delayA_vall']:
        out['changes'][name]=contrast(hits[name],hits['15'],valid,n)
    fp=load('boundary_fp32')
    assert fp['cases']==cases
    fp_g,_,_=paired(fp['arms'],cases,valid)
    # Same 153 paired recipients, no reselection after changing arithmetic.
    out['fp32']=fp_g
    original=np.array([n0*b0 for n0,b0 in (c['base'] for c in cases)])
    matched=valid&(parse(fp['arms']['clean']).reshape(-1,2)==original[:,None]).all(1)
    out['fp32_clean']=dict(**eligible(matched,n),arms=paired(fp['arms'],cases,matched)[0])
    return out

def legacy():
    data=load('legacy')
    confirm=read('confirm')
    native=read('natural')
    cs=confirm['cases']
    for h,label in [('7','7'),('8','8'),('78','(7, 8)')]:
        assert data['arms']['whole_'+h]==[r['ids'] for r in native['swap']['forward_'+label]]
    ok=np.zeros(len(cs),bool)
    ok[check(confirm)]=True
    assert data['pairs']==[[c['base'][0],c['base'][1],d] for c in cs for _,d in c['donors']]
    n,b,d=np.array(data['pairs']).T
    ok&=(parse(data['arms']['target'])==n*d).reshape(-1,2).all(1)
    rows,hits,labels=paired(data['arms'],cs,ok)
    return dict(**eligible(ok,labels),arms=rows,changes=contrast(hits['plus_later_78'],hits['whole_78'],ok,labels))

class Panel:
    def __init__(self,key):
        o=load(key)
        self.key=key
        self.pairs=o['pairs']
        split='dev' if key.endswith('_dev') or key.startswith('screen') or key=='selection' else 'test'
        exp=triples(split,key.startswith('short'))
        if key.startswith('screen'):exp=exp[::3]
        assert list(map(tuple,self.pairs))==exp,key
        self.n,self.b,self.d=np.array(self.pairs).T
        self.base=self.n*self.b
        self.target=self.n*self.d
        self.raw=o['arms'] if 'arms' in o else {k:o[k] for k in ['clean','target','edited']}
        self.y={k:parse(y) for k,y in self.raw.items()}
        self.first={k:np.array(v)[:,0]-15 for k,v in self.raw.items()}
        self.good=(self.y['clean']==self.base)&(self.y['target']==self.target)
        self.changed=self.good&(lead(self.target)!=lead(self.base))
        self.hits={k:a==self.target for k,a in self.y.items()}
        self.top={k:a==lead(self.target) for k,a in self.first.items()}
        self.carry=(self.n//10*self.d//10!=self.target//100)&(self.target>=100)
        self.all=np.ones_like(self.good)
        assert all(y.shape==self.n.shape for y in self.y.values())

    def summary(self):
        row=dict(**eligible(self.good,self.n),changed=count(self.changed),
                 base=count(self.y['clean']==self.base),target=count(self.y['target']==self.target),
                 carry=count(self.carry&self.changed),arms={})
        for k,y in self.y.items():
            row['arms'][k]=dict(**bins(self.good,correct=self.hits[k],preserve=y==self.base,invalid=y<0,
                                     first=self.top[k],changed_first=self.changed&self.top[k],
                                     carry_first=self.carry&self.changed&self.top[k]),
                                  all_correct=count(self.hits[k]),all_first=count(self.top[k]))
        return row
    def compare(self,a,b):
        return contrast(self.hits[a],self.hits[b],self.good,self.n)

def grid_results():
    a=Panel('natural_test')
    assert a.raw['identity']==a.raw['clean']
    diag=np.load(DATA/'representations.npz')
    assert np.array_equal(diag['facts'],GRID)
    clean=parse(diag['clean'].tolist())
    m=a.base//a.d
    eq=a.good&(m*a.d==a.base)&(m>=10)&(m<=99)
    ids=(m-10)*9+a.d-1
    eq[eq]&=clean[ids[eq]]==a.base[eq]
    pairs=[(int(n),int(b),int(m0),int(d)) for n,b,m0,d in zip(a.n[eq],a.b[eq],m[eq],a.d[eq])]
    out=dict(natural=a.summary(),equal=dict(**eligible(eq,a.n),**bins(eq,**{k:a.hits[k] for k in ['equal','equal_7','78','7']}),
                                         demo=sum((m0,d) in DEMO for n,b,m0,d in pairs)))
    out['equal']['examples']=[z for z,h in zip(pairs,a.hits['equal'][eq]) if h][:5]
    out['comparisons']={f'{x}-{y}':a.compare(x,y) for x,y in [('78','7'),('78','8'),('78','other'),('all','78'),('78','key'),('78','78_E'),('mean','78')]}
    other=Panel('specificity')
    assert all(a.raw[k]==other.raw[k] for k in ['clean','target'])
    assert a.raw['all']==other.raw['v16']
    for site in ['post15','post16']:
        assert np.all(other.first[site]==a.first['target'])
    out['specificity']=other.summary()
    out['rescue']=other.compare('post16_later78','post16')
    out['sdpa']=dict(kernel_same_answer=count(a.good&(a.y['78']==other.y['kernel78'])),
                     kernel_same_all_tokens=count(a.good&np.all(np.array(a.raw['78'])==other.raw['kernel78'],1)),
                     kernel_sham=count(a.good&(a.base==other.y['kernel_sham'])))
    out['wrong_code']=count(a.good&(a.y['wrong_label']==a.n*((a.d-2+3)%8+2)))
    out['short']=Panel('short_test').summary()
    out['natural_dev']=Panel('natural_dev').summary()
    out['short_dev']=Panel('short_dev').summary()
    sub=Panel('directions')
    assert sub.raw['full']==a.raw['78'] and sub.raw['agree']==a.raw['mean']
    out['directions']=sub.summary()
    e=np.array(load('directions')['third'])
    assert np.all((e!=sub.b)&(e!=sub.d))
    mask=a.good&(a.n*e>=100)&(sub.y['third']==a.n*e)
    out['conflict']=dict(**eligible(mask,a.n),arms={k:bins(mask,d=sub.hits[k],e=sub.y[k]==a.n*e) for k in ['agree','agree_third','d7','d8']})
    out['rank8_gap']=sub.compare('rank8','full')
    return out

def diagnostics():
    diag=np.load(DATA/'representations.npz')
    def var_fraction(x):
        x=x.astype('float64').reshape(90,9,-1)
        return float(x.mean(0).var(0).sum()/x.var((0,1)).sum())
    three=diag['facts'].prod(1)>=100
    r=diag['prompt'].shape[1]-2
    assert r==20
    return dict(total=len(three),long=count(three),attention_eq=diag['alpha0'][:,:,r].mean(0).tolist(),
                by_digit=[diag['alpha'+str(i)][three,:,r].mean(0).tolist() for i in range(3)],
                explained={'v':var_fraction(diag['v']),'7':var_fraction(diag['h0'][:,0]),'8':var_fraction(diag['h0'][:,1])},
                max_relative_error=max(float(diag['err'+str(i)].max()) for i in range(3)))

def crossed():
    o=load('crossed')
    n,b,d,m,z=np.array(o['pairs']).T
    f,g=n*b//100,n*d//100
    assert np.all((f!=g)&(m*d//100==f)&(z*b//100==g))
    assert np.all((m*d!=n*b)&(z*b!=n*d)&(m%10!=n%10)&(z%10!=n%10))
    assert set(n//10).isdisjoint(DEV) and (set(m//10)|set(z//10))<=DEV
    answers=dict(base=n*b,target=n*d,A=m*d,B=z*b)
    ok=np.logical_and.reduce([parse(o['baseline'][k])==v for k,v in answers.items()])
    top={k:np.asarray(y)-15 for k,y in o['top'].items()}
    assert np.array_equal(top['clean']+15,np.asarray(o['baseline']['base'])[:,0])
    rows={}
    for key in [k[2:] for k in top if k.startswith('A_')]:
        a,c=top['A_'+key],top['B_'+key]
        gap=np.subtract(o['contrast']['A_'+key],o['contrast']['B_'+key])
        rows[key]=dict(**bins(ok,Ag=a==g,Bg=c==g,Af=a==f,Bf=c==f,
                             multiplier=(a==g)&(c==f),digit=(a==f)&(c==g),
                             original=(a==f)&(c==f),new=(a==g)&(c==g)),
                      mean_gap=float(gap[ok].mean()))
    example=ok.copy()
    for arm,h1,h2 in [('78',g,f),('m20',f,g),('ztop',f,g),('7',g,f)]:
        example&=(top['A_'+arm]==h1)&(top['B_'+arm]==h2)
    return dict(**eligible(ok,n),arms=rows,examples=np.array(o['pairs'])[example][:5].tolist())

def alternatives(name):
    o=load(name)
    n,b,d,m=np.array(o['pairs']).T
    y={k:parse(v) for k,v in o['arms'].items()}
    first={k:np.array(v)-15 for k,v in o['first'].items()}
    answers=dict(clean=n*b,right=n*d,donor=m*d)
    if name=='four':answers['left']=m*b
    else:answers['next']=(m+1)*d
    assert np.all(np.diff(np.sort(np.stack(list(answers.values()))//100,axis=0),axis=0)>0)
    assert min(min(v) for v in answers.values())>=100
    ok=np.logical_and.reduce([y[k]==v for k,v in answers.items()])
    out=dict(**eligible(ok,n),first={},exact={})
    for k,x in first.items():out['first'][k]=bins(ok,**{name:x==a//100 for name,a in answers.items()})
    for k,x in y.items():out['exact'][k]=bins(ok,**{name:x==a for name,a in answers.items()})
    if name=='four':
        ex=ok&(y['LRall']==m*d)&(y['R']==n*d)&(y['Lall']==m*b)&(first['78']==n*d//100)&(first['m20']==m*d//100)
        out['examples']=np.array(o['pairs'])[ex][:4].tolist()
    else:
        assert np.all(m%10!=9)
        out['transitions']=len({(a,b) for a,b in zip(m[ok],d[ok])})
        out['paired']={}
        for k in [k[3:] for k in first if k.startswith('lo_')]:
            low,hi=first['lo_'+k],first['hi_'+k]
            out['paired'][k]=bins(ok,digit=(low==m*d//100)&(hi==(m+1)*d//100),
                                  multiplier=(low==n*d//100)&(hi==n*d//100),changed=low!=hi)
    return out

def pathways():
    p=Panel('paths_test')
    out={'paths_test':p.summary()}
    for name in ['paths_dev','circuit_dev','circuit_test','channels','refinement','screen_layers','screen_22',
                 'stress_original','stress_fresh','stress_times','temporal_test','temporal_new','precision']:
        data=Panel(name)
        out[name]=data.summary()
        if name in {'channels','refinement','stress_original','circuit_test','temporal_test'}:
            assert np.array_equal(data.good,p.good)
        if name=='channels':
            for k in ['clean','edited','block','target']:assert data.raw[k]==p.raw[k]
            out['keep_change']=data.compare('top_keep','block')
        if name=='precision':
            out['layout_mismatch']={label:count(data.y[label]!=data.y['single_'+arm]) for label,arm in [('clean','clean'),('78','edit')]}
    r=Panel('natural_test')
    out['block_change']=p.compare('edited','block')
    out['path_change']=p.compare('subtract','direct')
    q=Panel('precision')
    shared=p.good&r.good&q.good
    out['common']=dict(**eligible(shared,p.n),**bins(shared,natural=r.hits['78'],dual=p.hits['edited'],fp32=q.hits['78'],
            block=p.hits['block'],block_fp32=q.hits['block'],direct=p.hits['direct'],direct_fp32=q.hits['direct']))
    measures=load('ranking')
    top=measures['groups']['top']
    mean=np.array(measures['mean'])
    assert top==np.argsort(-mean)[:32].tolist()
    assert len(mean)==4864 and all(len(set(v))==32 for v in measures['groups'].values())
    diag=np.load(DATA/'evidence.npz')
    assert np.array_equal(diag['generated'],np.array(p.raw['edited'])[:,:3])
    evidence={}
    for j,power in enumerate([100,10,1]):
        g=p.target//power%10
        f=p.base//power%10
        ok=p.good&(g!=f)
        q=np.flatnonzero(ok)
        info=evidence[str(j)]={'n':len(q)}
        for k in diag.files:
            if k in ['gated','generated']:continue
            y=diag[k]
            a=y[q,:,j,g[q]]-y[q,:,j,f[q]]
            info[k]=float((a[:,0]-a[:,1]).mean())
    out['evidence']=dict(discovery=measures['n'],overlap=len(set(top)&set(measures['groups']['norm'])),
                         channels=top,positions=evidence)
    return out

def graph():
    sel=load('selection')
    threshold=sel['threshold']
    assert threshold==int(np.ceil(.9*sel['reference']))
    assert len(sel['masks'])==len(set(tuple(a) for a,b,c in sel['masks']))==256
    nodes,_,_=min([r for r in sel['masks'] if r[2]>=threshold],key=lambda r:(len(r[0]),-r[1],-r[2],r[0]))
    assert nodes==sel['nodes']
    graph=[[s,t] for t in nodes+[24] for s in [7,8]+nodes if s<t]
    for j,trials in enumerate(sel['removals']):
        assert [r[0] for r in trials]==graph
        valid=[r for r in trials if r[2]>=threshold]
        if valid:graph.remove(min(valid,key=lambda r:(-r[1],-r[2],r[0]))[0])
        else:assert j==len(sel['removals'])-1
    assert graph==sel['edges']
    out={'edges':graph,'nodes':nodes,'threshold':threshold}
    for name in ['selection','graph_test','graph_new']:
        p=Panel(name)
        data=load(name)
        assert data['edges']==graph
        ok=p.changed
        reference=p.top['edited']
        inputs=data['first'] if name!='selection' else {'graph':data['first']}
        hit={k:np.asarray(x)-15==p.target//100 for k,x in inputs.items()}
        if name!='selection':
            assert inputs['none']==inputs['zero']==np.array(p.raw['clean'])[:,0].tolist()
        assert count(ok)==data['n'] and count(reference&ok)==data['reference']
        row=dict(**eligible(ok,p.n),reference=count(reference&ok),carry=count(p.carry&ok),
                 all_clean=count(p.good),all_changed=count(p.target//100!=p.base//100),arms={})
        for k,y in hit.items():
            row['arms'][k]=dict(**bins(ok,correct=y,retained=y&reference,carry=p.carry&y),
                fresh=count(ok&y&~reference),overall=count(y&p.good),
                unfiltered=count((p.target//100!=p.base//100)&y))
        if name!='selection':
            row['vs_direct']=contrast(hit['graph'],hit['only20'],ok,p.n)
            row['vs_drop20']=contrast(hit['graph'],hit['drop_20'],ok,p.n)
        out[name]=row
    return out

def detached():
    o=load('detached')
    rec=load('decoder')
    assert list(map(tuple,o['test']))==TEST and o['test']==rec['test']
    assert list(map(tuple,o['training']))==TRAIN and o['training']==rec['training']
    assert set(n for n,b in TEST).isdisjoint(set(n for n,b in TRAIN))
    ref=np.load(DATA/'representations.npz')['clean']
    output={}
    for split,grid in [('dev',TRAIN),('test',TEST)]:
        n,b=np.array(grid).T
        t=n*b
        truth=lead(t)
        long=t>=100
        ids=ref[(n-10)*9+b-1]
        clean=parse(ids.tolist())
        carry=long&(truth!=(n//10*b//10))
        native=ids[:,0]-15
        y={k:np.array(v)-15 for k,v in o['first'][split].items()}
        assert len(np.unique(y['blank']))==1
        out=output[split]=dict(**eligible(long,n),short=count(~long),carry=count(carry),first={},decode={})
        out['native']=dict(long=count(long&(native==truth)),short=count(~long&(native==truth)),exact=count(long&(clean==t)),
                           exact_short=count(~long&(clean==t)),carry=count(carry&(native==truth)))
        for k,v in y.items():
            hit=v==truth
            out['first'][k]=dict(**bins(long,correct=hit,same=v==native,extra=hit&(v!=native),
                                       missed=(~hit)&(native==truth),carry=hit&carry),short=count(~long&hit))
        out['interaction']=contrast(y['four']==truth,y['additive']==truth,long,n)
        for k,v in rec['ids'][split].items():
            a=np.array(v)
            integer=parse(v)
            out['decode'][k]=dict(**bins(long,exact=integer==t,first=a[:,0]-15==truth,second=a[:,1]-15==t//10%10,
                                        third=a[:,2]-15==t%10,stop=a[:,3]==198,same=integer==clean),
                                  short=count(~long&(integer==t)))
    return output

def table():
    folds=load('unit_table')['folds']
    result={}
    for label,subset in [('screen',['-1']),('folds',list('01234'))]:
        pairs=[(x,d) for j in subset for x,d in folds[j]['pairs']]
        assert sorted(pairs)==[(x,d) for x in range(10) for d in range(1,10)]
        if label=='folds':
            assert all(x%5==int(j) for j in subset for x,d in folds[j]['pairs'])
        x,d=np.array(pairs).T
        goals=x*d%10
        correct={}
        for k in folds['-1']['prediction']:
            prediction=np.array([i for j in subset for i in folds[j]['prediction'][k]])-15
            correct[k]=count(prediction==goals)
            if k=='main':
                errors=[[a,b,int(pred),int(g)] for (a,b),pred,g in zip(pairs,prediction,goals) if pred!=g]
        result[label]=dict(n=len(pairs),correct=correct,errors=errors)
    return result

def units():
    u=load('units')
    x=load('consistency')
    assert u['pairs']==x['pairs']
    assert u['clean']==x['ids']['clean']
    assert u['first']['both']==x['third']['old_final']
    n,b,a,d=np.array(u['pairs']).T
    m=n//10*10+a
    goals={'old':n*b%10,'left':a*b%10,'right':n*d%10,'joint':a*d%10}
    assert np.all(np.diff(np.sort(np.stack(list(goals.values())),axis=0),axis=0)>0)
    expected=[[n,b,a,d] for n,b in TEST if n*b>=100 for a in range(10) for d in range(1,10)
              if len({n*b%10,n*d%10,a*b%10,a*d%10})==4]
    assert expected==u['pairs']
    ok=parse(u['clean'])==n*b
    scores={k:np.array(v)-15 for k,v in u['first'].items()}
    assert np.all(scores['base'][ok]==goals['old'][ok])
    truth=goals['joint']
    joint=scores['both']==truth
    out=dict(**eligible(ok,n),original_facts=len(set(zip(n[ok],b[ok]))),new_pairs=len(set(zip(a[ok],d[ok]))),
             all_four=count(ok&joint&(scores['left']==goals['left'])&(scores['right']==goals['right'])),
             all_joint=count(joint),arms={},comparisons={})
    for key,pred in scores.items():
        out['arms'][key]=bins(ok,**{k:pred==v for k,v in goals.items()})
    for key in ['fix20','add20','add_stack','full','min','h7','h8']:
        out['comparisons'][key]=contrast(joint,scores[key]==truth,ok,n)
    match=ok&(m*d>=100)&(parse(x['ids']['target'])==m*d)&~((m==67)&(d==5))
    consistency=dict(**eligible(match,n),third={},generation={})
    for key,y in x['third'].items():
        h=np.array(y)-15==truth
        consistency['third'][key]=dict(all=count(ok&h),matched=count(match&h))
    for key,arr in x['ids'].items():
        consistency['generation'][key]=bins(match,third=np.array(arr)[:,2]-15==truth,whole=parse(arr)==m*d)
    out['consistency']=consistency
    return out

def downstream():
    p=Panel('readout')
    ref=Panel('paths_test')
    for k in ('clean','edited','target','block'):
        assert p.raw[k]==ref.raw[k]
    out=p.summary()
    u=load('units_readout')
    ref=load('units')
    assert u['pairs']==ref['pairs'] and u['clean']==ref['clean']
    for k in ['base','left','right','both']:assert u['first'][k]==ref['first'][k]
    assert u['first']['add']==ref['first']['add20']
    n,b,a,d=np.array(u['pairs']).T
    ok=parse(u['clean'])==n*b
    rows={k:np.array(v)-15==a*d%10 for k,v in u['first'].items()}
    rms=np.array(u['rms'])[ok]
    out['units']=dict(n=count(ok),correct=bins(ok,**rows),
                      interaction_energy_fraction=float(np.square(rms[:,3]).sum()/np.square(rms[:,2]).sum()),
                      margins=np.array(u['margins'])[ok].mean(0).tolist(),
                      effect=contrast(rows['both'],rows['remove_digit'],ok,n))
    return out

def results():
    return dict(boundary=boundary(),legacy=legacy(),grid=grid_results(),diagnostics=diagnostics(),
                crossed=crossed(),four=alternatives('four'),adjacent=alternatives('adjacent'),
                pathways=pathways(),graph=graph(),detached=detached(),unit_table=table(),units=units(),
                readout=downstream())

if __name__=='__main__':
    out=results()
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('Offline checks passed. Counts are in circuit/results.json.')

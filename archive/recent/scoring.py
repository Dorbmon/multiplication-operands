"""Candidate exact-match scoring and deterministic site selection."""
from pathlib import Path
import gzip
import json
import numpy as np
from panel import sample
DATA=Path(__file__).resolve().parent/'data'
def load(name):
    return json.load(gzip.open(DATA/(name+'.json.gz')))
class Scores:
    def __init__(self,o):
        self.o=o
        n,b,d=np.array(o['pairs']).T
        self.n,self.b,self.d=n,b,d
        self.levels=len(o['heads'])
        self.kinds=o['meta']['layers']
        def label(a):return np.array([[o['meta']['digits'][int(i)] for i in str(x)]+o['meta']['nl'] for x in a])
        self.base=label(n*b)
        self.goal=label(n*d)
        assert np.all(self.base[:,0]!=self.goal[:,0])
        ids={k:np.array(v) for k,v in o['ids'].items()}
        self.hits={k:(v==self.goal).all(1) for k,v in ids.items()}
        self.first={k:v[:,0]==self.goal[:,0] for k,v in ids.items()}
        self.original=(ids['clean']==self.base).all(1)
        self.ok=self.original&self.hits['target']
        self.native_first=ids['clean'][:,0]==ids['reference'][:,0]
        self.values={}
        ix=np.arange(len(n))
        for k,v in o['digit_logits'].items():
            logits=np.asarray(v)
            self.values[k]=logits[ix,n*d//100]-logits[ix,n*b//100]
    def rank(self,k):
        m=self.ok
        if not m.any():m=np.ones_like(m)
        return self.count(k),float(self.values[k][m].mean())
    def count(self,k):return int((self.hits[k]&self.ok).sum())
    def select(self):
        L=self.levels
        all_layers=range(L)
        full=[i for i in all_layers if self.kinds[i]!='linear_attention']
        edge=max(all_layers,key=lambda i:self.rank('v'+str(i)))
        edge_full=max(full,key=lambda i:self.rank('v'+str(i)))
        def total(i):return self.count('R'+str(i)) if i<L else self.count('reference')
        split=max(all_layers,key=lambda i:total(i)-total(i+1))
        temp=max(all_layers,key=lambda i:self.rank('temp'+str(i)))
        return dict(split=split,edge=edge,full=edge_full,temp=temp)
    def presentation(self):
        print('N, eligible, suffix invariant',len(self.n),int(self.ok.sum()),int(self.native_first.sum()))
        print(self.select())
        for k in ('R','temp','v'):
            print(k,' '.join(str(self.count(k+str(i))) for i in range(self.levels)))
        print('v margins',' '.join(str(round(self.rank('v'+str(i))[1],1)) for i in range(self.levels)))
        print('sham,identity,all',*[self.count(k) for k in ['sham','identity','all']])
        for k in ['sham','identity']:print(k,'rows same',int(np.all(np.equal(self.o['ids'][k],self.o['ids']['reference']),1).sum()))
if __name__=='__main__':
    import sys
    for m in sys.argv[1:]:Scores(load(m+'_dev')).presentation()

def chosen_sites(dev):
    sel=dev.select()
    return sorted(set([sel['edge'],sel['full'],sel['split']]))

def rank_heads(dev,heads):
    selected={}
    for site in chosen_sites(dev):
        hs=range(dev.o['heads'][site])
        order=sorted(hs,key=lambda h:heads.rank(f'h{site}_{h}'),reverse=True)
        receiver=min(range(site,dev.levels),key=lambda i:heads.rank(f'm{site}_{i}'))
        selected[site]={'order':order,'receiver':receiver}
    return selected

def directly(key):
    p=load(key+'_free')
    screen=Scores(load(key+'_test'))
    assert p['pairs']==screen.o['pairs']
    y={k:np.asarray(v) for k,v in p['ids'].items()}
    hits={k:(a==screen.goal).all(1) for k,a in y.items()}
    ok=(y['clean']==screen.base).all(1)&hits['target']
    main={'v','vM','vE','vL','best','second','pair','rest'}
    rows={}
    for k,yes in hits.items():
        label=k+str(p['site']) if k in main else k
        comparison=screen.hits[label]
        if k=='clean':
            yes=(y[k]==screen.base).all(1)
            comparison=screen.original
        rows[k]=dict(correct=int((ok&yes).sum()),unfiltered=int(yes.sum()),same=int((yes==comparison).sum()),
                     first=int((ok&(y[k][:,0]==screen.goal[:,0])).sum()),preserve=int((ok&(y[k]==screen.base).all(1)).sum()))
    return dict(total=len(ok),n=int(ok.sum()),matched=int((ok&screen.ok).sum()),arms=rows)

def cross_score(key):
    s=load(key+'_cross')
    n,b,d=np.array(s['pairs']).T
    m,z=np.array(s['donors']).T
    bases={'clean':n*b,'target':n*d,'A':m*d,'B':z*b}
    digits=s['meta']['digits']
    def label(v):return np.array([[digits[int(i)] for i in str(x)]+s['meta']['nl'] for x in v])
    expected={k:label(a) for k,a in bases.items()}
    ids={k:np.array(v) for k,v in s['ids'].items()}
    ok=np.logical_and.reduce([(expected[k]==ids[k]).all(1) for k in expected])
    f,g=expected['clean'][:,0],expected['target'][:,0]
    assert np.all((f!=g)&(f==expected['A'][:,0])&(g==expected['B'][:,0]))
    assert np.all(ids['reference'][:,0]==ids['clean'][:,0])
    assert np.all(ids['reference']==ids['sham'])
    out=dict(total=len(n),n=int(ok.sum()),multiplicands=len(set(n[ok])),arms={})
    for site in ('best','pair','value','mlp'):
        a=ids['A_'+site][:,0]
        w=ids['B_'+site][:,0]
        out['arms'][site]=dict(multiplier=int((ok&(a==g)&(w==f)).sum()),digit=int((ok&(a==f)&(w==g)).sum()),
                              unchanged=int((ok&(a==f)&(w==f)).sum()),both_new=int((ok&(a==g)&(w==g)).sum()))
    return out

def paired(key):
    o=load(key+'_paired')
    cs=o['cases']
    meta=o['meta']
    dev=Scores(load(key+'_dev'))
    assert meta==dev.o['meta'] and o['site']==dev.select()['full']
    assert cs==json.loads((DATA.parents[1]/'extension/0_mul.json').read_text())['cases']
    assert o['facts']==[[i,j] for i in range(1,10) for j in range(1,10)]
    assert np.shape(o['isolated'])==(81,4)
    assert list(o['arms'])==['clean','identity','before','after','delay','rescue','restore','edge','donor']
    assert all(np.shape(t)==(2*len(cs),4) for t in o['arms'].values())
    translate={t:i for i,t in enumerate(meta['digits'])}
    def parse(seq):
        # Require the exact decimal string up to the first newline.
        if seq[0]==meta['digits'][0] and seq[1]!=meta['nl'][0]:return -1
        ans=0
        for j,t in enumerate(seq):
            if j and t==meta['nl'][0]:return ans
            if t not in translate:return -1
            ans=10*ans+translate[t]
        return -1
    clean={tuple(f):parse(y) for f,y in zip(o['facts'],o['isolated'],strict=True)}
    y={k:np.array(list(map(parse,v))).reshape(-1,2) for k,v in o['arms'].items()}
    assert o['arms']['identity']==o['arms']['clean']
    n,b=np.array([c['base'] for c in cs]).T
    base=n[:,None]*b[:,None]
    target=n[:,None]*np.array([[d for c,d in a['donors']] for a in cs])
    partial=np.array([a['partial'] for a in cs])[:,None]
    assert np.all((partial!=target)&(target!=base))
    ok=(y['clean']==base).all(1)
    ok&=np.array([all(clean[tuple(f)]==np.prod(f) for f in [c['local'],*c['donors']]) for c in cs])
    result=dict(total=len(n),n=int(ok.sum()),arms={})
    for k,pred in y.items():
        result['arms'][k]={a:int((ok&(pred==t).all(1)).sum()) for a,t in [('M',target),('P',partial),('unchanged',base)]}
        result['arms'][k]['invalid']=int((ok[:,None]&(pred<0)).sum())
    return result

def combination(key):
    from panel import rectangles
    o=load(key+'_combine')
    assert o['cases']==rectangles()
    dev=Scores(load(key+'_dev'))
    i=dev.select()['full']
    choice=rank_heads(dev,Scores(load(key+'_heads')))[i]
    assert o['site']==i and o['choice']==choice and o['meta']==dev.o['meta']
    n,b,m,d=np.array(o['cases']).T
    meta=o['meta']
    answers=[n*b,m*b,n*d,m*d]
    expected=np.array([[[meta['digits'][int(c)] for c in str(val)]+meta['nl'] for val in values] for values in answers])
    assert expected.shape==(4,200,4)
    assert np.all(np.diff(np.sort(expected[:,:,:3],axis=0),axis=0)>0)
    tokens={k:np.asarray(v) for k,v in o['ids'].items()}
    assert np.array_equal(tokens['base'],tokens['sham'])
    assert set(tokens)==set(['base','X','Y','goal','sham','left','right','joint','pair','block','insert','add','norm'])
    roles=['base','X','Y','goal']
    check={k:(v==expected).all(-1) for k,v in tokens.items()}
    ok=np.logical_and.reduce([check[k][i] for i,k in enumerate(roles)])
    out=dict(n=int(ok.sum()),total=len(n),left=len(set(n[ok])),site=i,arms={},events={},mask=np.flatnonzero(ok).tolist())
    for k,pred in check.items():
        out['arms'][k]=dict(**{label:int((ok&pred[j]).sum()) for j,label in enumerate(roles)},
            first=int(((tokens[k][:,0]==expected[-1,:,0])&ok).sum()),raw=int(pred[3].sum()))
    # A single query effect is not an entire recalculation. Require that both
    # single substitutions and the joint one all give their respective integers.
    single=check['left'][1]&check['right'][2]
    out['single']=int((ok&single).sum())
    for arm in ['joint','pair','insert','block','add','norm']:
        out['events'][arm]=dict(all_three=int((ok&single&check[arm][3]).sum()),
           loss=int((ok&check['joint'][3]&~check[arm][3]).sum()),
           gain=int((ok&~check['joint'][3]&check[arm][3]).sum()))
    return out

def interaction(key):
    f=combination(key)
    o=load(key+'_interactions')
    run=load(key+'_combine')
    assert o['cases']==run['cases'] and o['choice']==run['choice'] and o['site']==run['site']
    meta=o['meta']
    n,b,m,d=np.array(o['cases']).T
    def label(a):
        return np.array([[meta['digits'][int(i)] for i in str(v)]+meta['nl'] for v in a])
    ids={k:np.asarray(v) for k,v in o['ids'].items()}
    ok=np.logical_and.reduce([(ids[k]==label(v)).all(1) for k,v in zip(['base','X','Y','goal'],[n*b,m*b,n*d,m*d])])
    truth=label(m*d)
    hits={k:(v==truth).all(1) for k,v in ids.items()}
    target=hits['J']
    shared=ok&np.isin(np.arange(len(n)),f['mask'])
    out={'total':len(n),'n':int(ok.sum()),'shared':int(shared.sum()),'receiver':o['choice']['receiver'],
         'joint':int((target&ok).sum()),'layers':{},'replay':{}}
    arms=['same','output_sum','input_sum','no_local','no_cross','no_gate','no_norm','only_cross']
    for i in range(o['site'],len(meta['layers'])):
        assert np.all(ids[str(i)+'_same']==ids['J'])
        layer=out['layers'][str(i)]={}
        for arm in arms:
            name=f'{i}_{arm}'
            v=hits[name]
            layer[arm]=dict(correct=int((ok&v).sum()),loss=int((ok&target&~v).sum()),
                            gain=int((ok&~target&v).sum()),first=int((ok&(ids[name][:,0]==truth[:,0])).sum()))
        diag={p:np.asarray(o['stats'][f'{i}_{p}'])[ok] for p in ['total','cross','gate','norm','input']}
        mass=diag['total'][:,:,1].sum(0)
        assert np.all(mass>0)
        ratio=layer['fraction']={p:(d[:,:,1].sum(0)/mass).tolist() for p,d in diag.items() if p!='total'}
        assert np.allclose(sum(np.array(v) for v in ratio.values()),1,atol=2e-5)
    for fkey,ckey in [('joint','J'),('add',str(out['receiver'])+'_output_sum')]:
        actual=(np.asarray(run['ids'][fkey])==truth).all(1)
        out['replay'][fkey]=dict(same=int((actual==hits[ckey]).sum()),both=int((actual&hits[ckey]&shared).sum()))
    return out

def products_score(key):
    primary=interaction(key)
    o=load(key+'_bilinear')
    a=load(key+'_interactions')
    assert all(o[k]==a[k] for k in ['cases','bs','site','choice','meta'])
    n,b,m,d=np.array(o['cases']).T
    meta=o['meta']
    def label(rows):
        return np.array([[meta['digits'][int(i)] for i in str(v)]+meta['nl'] for v in rows])
    ids={k:np.array(v) for k,v in o['ids'].items()}
    for k in ['base','X','Y','goal','B','L','R','J']:assert o['ids'][k]==a['ids'][k]
    ok=np.logical_and.reduce([(ids[k]==label(v)).all(1) for k,v in zip(['base','X','Y','goal'],[n*b,m*b,n*d,m*d])])
    assert int(ok.sum())==primary['n']
    truth=label(m*d)
    joint=(ids['J']==truth).all(1)
    result={}
    for i in range(o['site'],len(meta['layers'])):
        p=f'{i}_'
        vars={k[len(p):]:v for k,v in ids.items() if k.startswith(p)}
        assert np.array_equal(vars['same'],ids['J'])
        assert np.array_equal(vars['no_cross'],a['ids'][p+'no_cross'])
        row=result[str(i)]={}
        for k,v in vars.items():
            hit=(v==truth).all(1)
            row[k]=dict(correct=int((ok&hit).sum()),gain=int((ok&hit&~joint).sum()),loss=int((ok&joint&~hit).sum()),
                        first=int((ok&(v[:,0]==truth[:,0])).sum()))
        values={k[len(p):]:np.asarray(v) for k,v in o['stats'].items() if k.startswith(p)}
        for k in ['random','scramble','permuted']:
            assert np.allclose(values[k],values['cross'],rtol=1e-4,atol=1e-5)
        assert np.allclose(values['change'],values['matched'],rtol=1e-4,atol=1e-5)
        row['stats']={k:q[ok].mean(0).tolist() for k,q in values.items()}
        row['positive']={k:(q[ok]>0).sum(0).tolist() for k,q in values.items() if k.startswith('cos_')}
    return result

def ordinary_score(key):
    from panel import directions,DEV
    p=load(key+'_ordinary')
    dev=Scores(load(key+'_dev'))
    assert p['site']==dev.select()['full'] and p['meta']==dev.o['meta']
    assert p['facts']==[[n,b] for n in range(10,100) for b in range(1,10)] and p['prefix']==[1,2]
    raw=np.load(DATA/(key+'_ordinary.npz'))
    idx=np.array(directions())
    n,b,m,d,seen=idx.T
    labels=np.stack([n*b,m*b,n*d,m*d],1)//100
    all_rows=np.ones(len(n),bool)
    assert np.all(np.diff(np.sort(labels,axis=1),axis=1)>0)
    cols=np.array([a*b for a in range(10,100) if a//10 not in DEV and a!=67 for b in range(1,10)])
    lead=np.array([int(str(v)[0]) for v in cols])
    units=(np.arange(10)[:,None]*np.arange(1,10)[None,:]%10).flatten()
    rawarr=np.asarray(p['facts'])
    a,b=rawarr.T
    digits=np.asarray(p['meta']['digits'])
    test=np.flatnonzero(~np.isin(a//10,list(DEV))&(a!=67))
    assert np.all((a*b)[test]==cols)
    out=dict(n=len(cols),long=int((cols>=100).sum()),layers={},
        native_first=int((np.asarray(p['first'])[test]==digits[lead]).sum()),
        native_third=int((np.asarray(p['third'])[test]==digits[cols%10]).sum()))
    for i in range(p['site'],len(p['meta']['layers'])):
        r=out['layers'][str(i)]={}
        v={k[len(str(i))+1:]:raw[k] for k in raw.files if k.startswith(str(i)+'_')}
        a=v['direct_add']
        c=v['direct_cross']
        k=v['direct_native']
        assert a.shape==k.shape==c.shape==(4472,10)
        scores=np.take_along_axis(c,labels,axis=1)
        val=scores[:,0]-scores[:,1]-scores[:,2]+scores[:,3]
        for label,mask in [('all',all_rows),('extra',seen==0),('seen',seen==1)]:
            def count(y):return int((y&mask).sum())
            positive=val>0
            all_four=positive[mask].reshape(-1,4).all(1)
            r[label]=dict(n=count(mask),positive=count(positive),
                  all_four=int(all_four.sum()),target_above_singles=count(scores[:,3]>scores[:,1:3].max(1)),
                  target_above_base=count(scores[:,3]>scores[:,0]),
                  **{name:count(arr.argmax(1)==labels[:,3]) for name,arr in [('mix',a+c),('add',a),('cross',c),('native',k)]})
        for var in ['native','add','mix']:
            x=v['lead_'+var].reshape(-1,10).argmax(1)
            ok=x==lead
            z=v['units_'+var].reshape(-1,10).argmax(1)
            r[var]=dict(leading=int(ok.sum()),long=int(ok[cols>=100].sum()),units=int((z==units).sum()))
    return out

def conditional_check(key):
    """The two other diagonals have identical three *observed* digits.

    Pair all directed contrasts from the unused rectangles with the same
    three leading digits but different missing digits. The basic unit for
    equal weighting is an unordered pair of answer classes within a triple.
    """
    from panel import directions
    import itertools
    o=load(key+'_ordinary')
    n,b,m,d,seen=np.asarray(directions()).T
    rows=np.column_stack([n*b,m*b,n*d,m*d])//100
    groups={}
    for i in np.flatnonzero(~seen.astype(bool)):
        base,x,y,j=map(int,rows[i])
        groups.setdefault((base,x,y),{}).setdefault(j,[]).append(int(i))
    pairs=[]
    per_group=[]
    unique=set()
    for h in groups.values():
        for u,v in itertools.combinations(sorted(h),2):
            z=list(itertools.product(h[u],h[v]))
            pairs.extend(z)
            per_group.append(len(z))
            unique.update(h[u]+h[v])
    a,b=np.array(pairs).T
    assert np.all(rows[a,:3]==rows[b,:3]) and np.all(rows[a,3]!=rows[b,3])
    out=dict(n_pairs=len(pairs),involved=len(unique),triples=sum(len(h)>=2 for h in groups.values()),
             comparisons=len(per_group),layers={})
    raw=np.load(DATA/(key+'_ordinary.npz'))
    for i in range(o['site'],len(o['meta']['layers'])):
        data=out['layers'][str(i)]={}
        c=raw[f'{i}_direct_cross'].astype(float)
        y=raw[f'{i}_direct_add'].astype(float)
        z=raw[f'{i}_direct_native'].astype(float)
        for k,x in [('cross',c),('add',y),('mix',c+y),('native',z)]:
            # Symmetric ranking. Remove any preference common to the two inputs.
            u,v=rows[a,3],rows[b,3]
            h0=x[a,u]-x[a,v]
            h1=x[b,u]-x[b,v]
            delta=h0-h1
            score=(delta>0).astype(float)+.5*(delta==0)
            weights=np.add.reduceat(score,np.cumsum([0]+per_group[:-1]))/per_group
            data[k]=dict(ordered=int((delta>0).sum()),both_top=int(((h0>0)&(h1<0)).sum()),
                         ties=int((delta==0).sum()),macro=float(weights.mean()),
                         groups_pos=int((np.add.reduceat(delta,np.cumsum([0]+per_group[:-1]))>0).sum()))
    return out

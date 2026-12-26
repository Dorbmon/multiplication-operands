"""Pure NumPy diagnostics for the subspace exchanges and their generalization."""
from pathlib import Path
import json
import gzip
import numpy as np
from panel import cases,facts,terms,six,split

ROOT=Path(__file__).resolve().parent
def load(name):
    return json.load(gzip.open(ROOT/'data'/(name+'.json.gz')))
def ntrue(v):return int(np.count_nonzero(v))
def cells(data):
    f=facts()
    assert data['facts']==list(map(list,f))
    y=np.array(data['clean'])
    assert y.shape==(len(f),4)
    target=np.array([[15+int(x) for x in str(n*b)]+[198] for n,b in f])
    valid=(y==target).all(1)
    assert np.array_equal(np.array(data['prefix'])[valid],y[valid,:2])
    return valid
def check_basis(x):
    assert x.shape[0]==896 and x.shape[1] in (2,8,16,32)
    assert np.allclose(x.T@x,np.eye(x.shape[1]),atol=1e-5)
class Panel:
    def __init__(self,info,name,subset):
        axis=name.split('_')[0]
        cs=cases(subset=='dev',axis)
        f=facts()
        if name.endswith('_six'):cs=[(i,j) for i,j in cs if six(f[i],f[j])]
        assert np.array_equal(info['indices'][subset],cs)
        a,b=np.array(cs).T
        self.ix=a
        self.other=b
        self.ok=cells(info)[a]&cells(info)[b]
        n,g=np.array(f)[a].T
        m,d=np.array(f)[b].T
        assert np.all((n//10!=m//10)&(n%10!=m%10)&(g!=d))
        self.nb=n*g
        self.md=m*d
        self.tgt={}
        self.same=self.nb//10%10+15
        self.donor=self.md//10%10+15
        self.inputs=n
        self.q=m//10*d
        self.pairs=np.stack([m//10,d],-1)
        self.labels=[(n[i],g[i],m[i],d[i]) for i in range(len(n))]
        for offset in (0,1):
            t,k=np.array([terms(*row,offset) for row in f]).T
            if offset==0:
                assert np.all((t[b]+k[a])//10==self.nb//100)
                assert np.all((t[a]+k[b])//10==self.nb//100)
                assert np.all(self.nb//100==self.md//100)
            self.tgt[offset]=np.stack([t[b]+k[a],t[a]+k[b],t[b]+k[b]],axis=-1)%10+15
        y=np.column_stack([self.same,self.tgt[0]])
        if name.endswith('_six'):y=np.column_stack([y,self.tgt[1][:,:2]])
        assert np.all(np.diff(np.sort(y,axis=-1),axis=-1)>0)
        self.summary=dict(total=len(cs),eligible=ntrue(self.ok),facts=len(set(a[self.ok])),left=len(set(n[self.ok])))
    def score(self,values,offset):
        y=np.asarray(values)
        assert y.shape==self.tgt[offset].shape and np.all((y>=0)&(y<151936))
        hits=y==self.tgt[offset]
        def count(z):return np.sum(z[self.ok],axis=0).tolist()
        return dict(hits=count(hits),both_single=ntrue(self.ok&hits[:,:2].all(1)),all_three=ntrue(self.ok&hits.all(1)),
                  retained=count(y==self.same[:,None]),donor=count(y==self.donor[:,None]),
                  unfiltered=hits.sum(0).tolist(),other_rule=count(y==self.tgt[1-offset]))
    def complete(self,record,raw):
        assert np.array_equal(record['pairs'],np.column_stack([self.ix,self.other]))
        out={}
        ids={k:np.array(v) for k,v in record['ids'].items()}
        base=np.array([[15+int(c) for c in str(p)]+[198] for p in self.nb])
        valid=self.ok&(ids['clean']==base).all(1)
        out['n']=ntrue(valid)
        for idx,k in enumerate(['T','K','both','full']):
            data=ids[k]
            assert np.array_equal(data[:,0],ids['clean'][:,0])
            answer=base.copy()
            answer[:,1]=self.tgt[0][:,min(idx,2)]
            z=np.array(raw['full']) if k=='full' else np.array(raw['runs']['760_8_0']['test'])[:,idx]
            out[k]=dict(exact=ntrue(valid&(data==answer).all(1)),tens=ntrue(valid&(data[:,1]==answer[:,1])),
                        same_units=ntrue(valid&(data[:,2]==answer[:,2])),agreement=ntrue(valid&(data[:,1]==z)))
        return out
    def invariance(self,values):
        # Same high product from two or more distinct high factorizations.
        y=np.asarray(values)
        groups={}
        for i in np.flatnonzero(self.ok):
            h=groups.setdefault((self.ix[i],self.q[i]),{})
            a=h.setdefault(tuple(self.pairs[i]),[])
            a.append(i)
        ok=[h for h in groups.values() if len(h)>=2]
        def successes(h):
            return [np.all(y[j,0]==self.tgt[0][j,0]) for j in h.values()]
        return dict(groups=len(ok),every=sum(int(all(successes(h))) for h in ok),
           some=sum(int(any(successes(h))) for h in ok))
def table(name,rows):
    (ROOT.parent/'tables'/(name+'.tex')).write_text(''.join(' & '.join(map(str,r))+r' \\'+'\n' for r in rows))
def summarize():
    e=load('exchange')
    bases=np.load(ROOT/'data'/'bases.npz')
    a,b=Panel(e,'tens','dev'),Panel(e,'tens','test')
    stages={}
    rows=[]
    for s in range(16,25):
        d=e['runs'][str(s)]
        layer={}
        for off in (0,1):
            check_basis(bases[f'{s}_{off}'])
            pred=d[str(off)]
            layer[str(off)]=dict(dev=a.score(pred['dev'],off),test=b.score(pred['test'],off))
        layer['full_donor']=ntrue((np.array(d['full'])==b.donor)&b.ok)
        layer['random']=b.score(d['random'],0)
        stages[s]=layer
        rows.append([s,*layer['0']['dev']['hits'][:2],*layer['0']['test']['hits'],*layer['1']['test']['hits'][:2]])
    selected=[max(stages,key=lambda s:sum(stages[s][str(o)]['dev']['hits'][:2])) for o in (0,1)]
    assert e['selected']==selected
    table('exchange',rows)
    print('Selection',selected,'dev',a.summary,'test',b.summary)
    r=dict(sites=stages,selected=selected,development=a.summary,test=b.summary,axes={})
    alt=load('sensitivity')
    c=load('completion')
    mats=np.load(ROOT/'data'/'robust.npz')
    rows=[]
    assert alt['site']==selected[0]
    names={'tens':'Left tens','units':'Left units','rhs':'Multiplier','equation':'Equation',
           'high':'High pair','low':'Low pair','tens_six':'Tens, six','equation_six':'Equation, six'}
    assert set(names)==set(alt['axes'])
    for name in names:
        data=alt['axes'][name]
        a,b=Panel(data,name,'dev'),Panel(data,name,'test')
        assert not set(a.ix).intersection(b.ix)
        result=r['axes'][name]=dict(dev=a.summary,test=b.summary,sensitivity={},random=b.score(data['random'],0),
                full_donor=ntrue((np.array(data['full'])==b.donor)&b.ok))
        for key,v in data['runs'].items():
            x=mats[name+'_'+key]
            check_basis(x)
            offset=int(key.split('_')[-1])
            result['sensitivity'][key]=dict(dev=a.score(v['dev'],offset),test=b.score(v['test'],offset))
        k='760_8_0'
        result['invariance']=b.invariance(data['runs'][k]['test'])
        if name=='tens':
            assert result['sensitivity'][k]==stages[selected[0]]['0']
        first,second=[result['sensitivity']['760_8_'+o]['test']['hits'] for o in '01']
        exact=['--','--']
        if not name.endswith('_six'):
            rec=result['completion']=b.complete(c['results'][name],data)
            exact=[rec[k]['exact'] for k in ['T','K']]
        print(name, b.summary['eligible'],first, second,exact,result['invariance'])
        rows.append([names[name],b.summary['eligible'],*first[:2],*second[:2]])
    table('splits',rows)
    (ROOT/'results.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':summarize()

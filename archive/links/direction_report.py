"""Paired gains and losses by recipient and correlations of the two writes."""
import numpy as np


def analyze(load,table):
    natural=load('natural_test','circuit')
    o=load('headspace')
    assert o['pairs']==natural['pairs'] and o['ids']['pair']==natural['arms']['78']
    n,b,d=np.array(o['pairs']).T
    def label(x):return np.array([[15+int(t)for t in str(y)]+[198]for y in x])
    base=label(n*b)
    goal=label(n*d)
    allids={k:np.asarray(v)[:,:4]for k,v in {**natural['arms'],**o['ids']}.items()}
    assert all(y.shape==goal.shape for y in allids.values())
    ok=(allids['clean']==base).all(1)&(allids['target']==goal).all(1)
    hit={k:(v==goal).all(1) for k,v in allids.items()}
    count=lambda z:int((ok&z).sum())
    assert int(ok.sum())==2204
    out=dict(n=int(ok.sum()),arms={},geometry={},intervals={})
    for k,y in allids.items():
        out['arms'][k]=dict(correct=count(hit[k]),first=count(y[:,0]==goal[:,0]),
          two=count((y[:,:2]==goal[:,:2]).all(1)),raw=int(hit[k].sum()),base=count((y==base).all(1)),
          lost=count(hit['pair']&~hit[k]),gained=count(hit[k]&~hit['pair']))
    for i,z in o['geometry'].items():
        a={k:np.asarray(v)[ok]for k,v in z.items()}
        assert all(t.shape==(2204,) and np.isfinite(t).all()for t in a.values())
        assert np.allclose(a['size']**2,a['size7']**2+a['size8']**2+2*a['cos']*a['size7']*a['size8'],
                           atol=1e-5,rtol=2e-5)
        a['ratio']=a['size8']/a['size7']
        out['geometry'][i]={k:dict(mean=float(t.mean()),quartiles=np.quantile(t,[.25,.5,.75]).tolist())
           for k,t in a.items()}
    group=np.unique(n[ok],return_inverse=True)[1]
    total=np.bincount(group)
    draws=np.random.default_rng(1746).integers(0,len(total),size=(10000,len(total)))
    for k in ['amplitude7','amplitude8','weight7','orth8','reverse','wrong','swap']+[f'comp{i}'for i in range(9,14)]:
        z=hit['pair'][ok].astype(int)-hit[k][ok].astype(int)
        sums=np.bincount(group,weights=z)
        out['intervals'][k]=dict(overall=float(z.mean()),average=float(np.mean(sums/total)),
            limits=np.quantile(sums[draws].sum(1)/total[draws].sum(1),[.025,.975]).tolist())
    names={'pair':'H7 and H8','7':'H7','8':'H8','amplitude7':'Size H7','amplitude8':'Size H8',
        'weight7':'Sum on H7','weight8':'Sum on H8','double7':'Twice H7','swap':'Swap weights',
        'project7':'Project on H7','project8':'Project on H8','orth8':'Orthogonal H8','orth7':'Orthogonal H7',
        'wrong':'Other digit H8','reverse':'Reverse H8'}
    for j in range(9,14):names[f'comp{j}']=f'H{j} for H8'
    table('directions',[[name,*[out['arms'][k][c]for c in ['first','two','correct','lost','gained']]] for k,name in names.items()])
    table('queries',[[h,i,*[out['arms'][f'{op}{h}{i}'][c]for op in ['add','omit']for c in ['first','two','correct']]]
          for h in [7,8]for i in range(3)])
    return out

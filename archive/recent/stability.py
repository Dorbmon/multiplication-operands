"""Selection sensitivity for all scans, including disjoint split halves."""
from pathlib import Path
import sys,json
import numpy as np
from scoring import Scores,load
from checkpoints import MODELS
from panel import sample
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'whole'))
import scheme

def pick(matrix,values,masks,least=False):
    s=matrix.astype(float)@masks.T
    v=values@masks.T
    if least:
        s=-s
        v=-v
    top=s==s.max(0)
    return np.argmax(np.where(top,v,-np.inf),axis=0)

def sweep(score,mask):
    d=score.levels
    def data(keys,source=None):
        f=score.hits if source is None else source
        return np.array([f[k]for k in keys])
    weights=mask*score.ok
    assert np.all(weights.sum(1))
    res=data(['R'+str(i)for i in range(d)]+['reference']).astype(float)
    r=(res[:-1]-res[1:])@weights.T
    a=r.argmax(0)
    vs=['v'+str(i)for i in range(d)]
    b=pick(data(vs),data(vs,score.values),weights)
    assert score.select()['split']==a[0] and score.select()['edge']==b[0]
    return a,b

def group(score,site,masks):
    weights=masks*score.ok
    assert np.all(weights.sum(1))
    def mat(keys):return np.array([score.hits[k]for k in keys],float),np.array([score.values[k]for k in keys])
    names=[f'h{site}_{h}'for h in range(score.o['heads'][site])]
    hits,val=mat(names)
    first=pick(hits,val,weights)
    q=hits@weights.T
    q[first,np.arange(q.shape[1])]=-1
    second=np.argmax(np.where(q==q.max(0),val@weights.T,-np.inf),axis=0)
    receiver=site+pick(*mat([f'm{site}_{i}'for i in range(site,score.levels)]),weights,least=True)
    return first,second,receiver

def worst(dev,split,read):
    """A strict win on every left subset is a finite, additive comparison."""
    from itertools import combinations
    vals=np.unique(dev.n)
    lens=len(vals)
    matrix=(vals[:,None]==dev.n)&dev.ok[None]
    def hits(key):return dev.hits[key].astype(int)
    residual=np.array([hits('R'+str(i))for i in range(dev.levels)]+[hits('reference')])
    scores={'drop':residual[:-1]-residual[1:],
            'read':np.array([hits('v'+str(i))for i in range(dev.levels)])}
    out={}
    for name,table in scores.items():
        s=split if name=='drop' else read
        allgaps=(table[s]-table)@matrix.T
        sites=np.delete(np.arange(len(allgaps)),s)
        gaps=allgaps[sites]
        minima=np.sort(gaps,axis=1).cumsum(1)
        worst=minima.min(0)
        for k in (1,2,3):
            pieces=np.array(list(combinations(range(lens),k)))
            assert int(gaps[:,pieces].sum(-1).min())==worst[k-1]
        invalid=np.flatnonzero(worst<=0)
        last=int(invalid[-1]+1)if len(invalid) else 0
        issue={}
        if last:
            i=int(minima[:,last-1].argmin())
            u=gaps[i].argsort(kind='stable')[:last]
            assert gaps[i,u].sum()==worst[last-1]
            issue=dict(other=int(sites[i]),left=vals[u].tolist(),gap=int(worst[last-1]))
        out[name]=dict(worst=worst.tolist(),threshold=last+1 if last<lens else None,
                       witness=issue,gap13=int(worst[12]),gap14=int(worst[13]))
    return out

def one(dev,heads):
    assert dev.o['pairs']==heads.o['pairs']==list(map(list,sample('dev')))
    n=dev.n
    blocks,inv=np.unique(n,return_inverse=True)
    size=len(blocks)
    rng=np.random.default_rng(11026)
    # Keep identical splits across models. All decisions on a given half
    # use eligibility as evaluated in that particular batch.
    design=rng.random((5000,size)).argsort(axis=1)<size//2
    observed=np.ones((1,len(n)),int)
    exclusions=np.array([n//10!=a for a in (2,5,8)])
    split=design[:,inv]
    x=np.concatenate([observed,exclusions,split,~split])
    s,v=sweep(dev,x)
    a,b=s[4:],np.roll(v[4:],len(split))
    bootstrap=rng.multinomial(size,np.full(size,1/size),10000)
    w=np.concatenate([observed,bootstrap[:,inv]])
    di,si=int(s[0]),int(v[0])
    f,p,r=group(heads,si,w)
    def ok(hits):return int(hits[1:].sum())
    q=dev.select()
    assert q['split']==di and q['edge']==si
    many=np.sort(np.stack([f,p]),axis=0)
    pairs=ok((many==many[:,0:1]).all(0))
    counts=np.bincount(r[1:],minlength=dev.levels)
    return dict(worst=worst(dev,di,si),n=int(dev.ok.sum()),blocks=size,eligible_blocks=len(np.unique(n[dev.ok])),site=si,
        **({'split':di} if di!=si else {}),
        same=int((a==b).sum()),both=int(((a==di)&(b==si)).sum()),
        drop=int((a==di).sum()),value=int((b==si).sum()),
        omit={str(h):[int(i),int(j)]for h,i,j in zip((2,5,8),s[1:4],v[1:4])},
        head=int(f[0]),pair=many[:,0].tolist(),mlp=int(r[0]),best=ok(f==f[0]),pairs=pairs,
        receiver=ok(r==r[0]),frequencies=counts.tolist())

def main():
    results={}
    for k in MODELS:
        results[k]=one(*[Scores(load(k+'_'+split))for split in ('dev','heads')])
    for k in scheme.MODELS:
        results[k]=one(*[scheme.Local(scheme.load(k,split))for split in ('dev','heads')])
    names=['Qwen2.5-0.5B','Qwen3.5-0.8B','Qwen3.5-4B','Qwen3.5-9B-Base','Gemma 4 12B IT','Qwen4-35B-A3B','SmolLM2-1.7B','SmolLM3-3B','OLMo 2 1B']
    names+=['Granite 4.1 Base','Granite 4.2']
    assert list(results)==['q25','q35s','q35m','q35b','g4','q4','sm2','sm3','olmo','g41','g42']
    rows=[]
    guarantees=[]
    for label,r in zip(names,results.values()):
        di=r.get('split',r['site'])
        sites=f"{di}/{r['site']}" if di!=r['site'] else r['site']
        guarantees.append([label,sites,r['n'],*[r['worst'][k][v] if r['worst'][k][v] is not None else '--'
                    for k in ['drop','read'] for v in ('threshold','gap13')],*[f"{r[k]/10000:.3f}" for k in ('best','pairs','receiver')]])
        rows.append([label,sites,r['n'],r['eligible_blocks'],*[f"{r[k]/10000:.3f}" for k in ('drop','value','same','both')],
                     sum(v==[di,r['site']] for v in r['omit'].values()),*[f"{r[k]/10000:.3f}" for k in ('best','pairs','receiver')]])
    (ROOT.parent/'tables'/'series_worst.tex').write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n'for row in guarantees))
    (ROOT/'stability.json').write_text(json.dumps(results,indent=2)+'\n')
    (ROOT.parent/'tables'/'series_stability.tex').write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n'for row in rows))
if __name__=='__main__':main()

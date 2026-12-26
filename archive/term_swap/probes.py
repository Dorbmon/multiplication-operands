"""Compare held-out numerical readout with an explicit additive nuisance model."""
import numpy as np
from protocol import facts, FOLDS, SITE

def error(y,p):
    delta=p-y
    assert np.all(np.isfinite(delta))
    good=np.rint(p)==y
    return dict(n=len(y),sse=float(delta@delta),rmse=float(np.sqrt(np.mean(delta**2))),
                right=int(good.sum()),mae=float(np.abs(delta).mean()))

def partial(d,a,y):
    """Train on d[0], a[0] and y. The pair arrays contain train then test."""
    p,q=d
    x,z=a
    # Remove the least-squares contribution of the nuisance model from
    # the inputs to the ridge estimator as well as from its response.
    pinv=np.linalg.pinv(p,rcond=1e-10)
    B=pinv@y
    W=pinv@x
    remain=x-p@W
    g=remain@remain.T
    reg=.01*np.trace(g)/len(g)
    assert reg>0
    coeff=np.linalg.solve(g+reg*np.eye(len(g)),y-p@B)
    shift=(z-q@W)@(remain.T@coeff)
    return q@B, q@B+shift

def center(arr,group):
    z=arr.copy()
    for k in np.unique(group):
        z[group==k]-=z[group==k].mean(axis=0)
    return z

def tables(f):
    n,b=np.asarray(f).T
    a,u=np.divmod(n,10)
    product=n*b
    prefix=product//10
    unit=product%10
    I=np.eye(10)
    d=np.hstack([I[a],I[u],I[b]])
    observed=np.hstack([d,I[prefix//10]])
    more=np.hstack([observed,I[prefix%10],I[unit]])
    y=np.stack([a*b,(u*b)//10],1).astype(float)
    assert np.array_equal(y.sum(1),prefix)
    return n,b,a,u,prefix,d,observed,more,y

def contrast(d,states,pairs):
    n,b,a,u,prefix,digits,_,_,Y=tables(facts())
    seen=np.asarray(d['valid'])
    folds=np.asarray(d['folds'])
    y=Y[:,1]
    predictions={}
    for j in FOLDS:
        train=seen&(folds!=j)
        test=seen&(folds==j)
        group=prefix[train]
        y0=center(y[train],group)
        x=center(digits[train],group),digits[test]
        for site,r in states.items():
            a0,a1=partial(x,(center(r[train],group),r[test]),y0)
            for code,p in [('digits',a0),(site,a1)]:
                predictions.setdefault(code,np.zeros(len(y)))[test]=p
    out={}
    for panel,rows in pairs.items():
        i,j=np.array(rows).T
        ok=seen[i]&seen[j]
        i,j=i[ok],j[ok]
        assert np.array_equal(folds[i],folds[j])
        assert np.array_equal(prefix[i],prefix[j])
        assert np.all(y[i]!=y[j])
        if panel=='exact':assert np.array_equal(n[i]*b[i],n[j]*b[j])
        q=y[i]-y[j]
        result=out[panel]={}
        for label,p in predictions.items():
            diff=p[i]-p[j]
            z=result[label]=error(q,diff)
            z['relative']=z['sse']/float(q@q)
            z['order']=int((q*diff>0).sum())
            z['ties']=int((q*diff==0).sum())
            z['by_tens']={}
            for r in np.unique(n[i]//10):
                pick=n[i]//10==r
                z['by_tens'][str(r)]=error(q[pick],diff[pick])
    return out

def general(d,states):
    n,b,a,u,prefix,digits,observed,more,y=tables(facts())
    seen=np.asarray(d['valid'])
    ig,jg=(a+b)%3,(u+b)%3
    out={}
    for k,c in [('given',observed),('oracle',more)]:
        pred={}
        coverage=np.zeros(len(y),int)
        support=np.zeros(len(y),bool)
        labels=y.copy()
        if k=='oracle':labels[:,0]-=prefix

        for i in FOLDS:
            for j in FOLDS:
                tr=seen&(ig!=i)&(jg!=j)
                te=seen&(ig==i)&(jg==j)
                coverage+=te
                support[te]=np.linalg.norm(c[te]-c[te]@np.linalg.pinv(c[tr],rcond=1e-10)@c[tr],axis=1)<1e-8
                for factor in [a,u]:
                    vals=10*factor+b
                    assert set(vals[tr]).isdisjoint(vals[te])
                for site,x in states.items():
                    p0,p1=partial((c[tr],c[te]),(x[tr],x[te]),labels[tr])
                    for label,values in [('digits',p0),(site,p1)]:
                        pred.setdefault(label,np.zeros_like(y))[te]=values
        assert np.array_equal(coverage,seen)
        result=out[k]={}
        for label,p in pred.items():
            if k=='oracle':
                p[:,0]+=prefix
                assert np.allclose(p[seen].sum(1),prefix[seen],atol=1e-5)
            result[label]={term:error(ys,ps) for term,ys,ps in zip(['T','K'],y[seen].T,p[seen].T)}
            for term,ys,ps in zip(['T','K'],y[support].T,p[support].T):
                result[label][term]['supported']=error(ys,ps)
    return out

def score(d,states,concatenate):
    pairs={name:concatenate(d,tags,SITE[d['key']])[0]for name,tags in [('exact',['identical']),('matched',['identical','same_tens'])]}
    return dict(contrast=contrast(d,states,pairs),general=general(d,states))

def tabulate(report,names,table):
    rows=[]
    for k,o in report.items():
        data=o['probes']
        for site,r in data['contrast']['exact'].items():
            row=[names[k],site]
            for w in [r,data['contrast']['matched'][site]]:
                row.extend([w['order'],w['right'],f"{w['relative']:.3f}"])
            for s,g in [('given','T'),('given','K'),('oracle','K')]:
                w=data['general'][s][site][g]
                row.extend([w['right'],f"{w['rmse']:.3f}"])
            rows.append(row)
    table('probes',rows)

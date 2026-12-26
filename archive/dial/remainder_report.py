"""Intervention effects across matched donors with a common competing background."""
import numpy as np
import json,gzip
from remainder_plan import ARMS,plan
from geometry import DATA,grid,product,digits

def count(x):return int(x.sum())
def measure(meta,ref):
    d=json.load(gzip.open(DATA/'remainder.json.gz'))
    assert d['arms']==ARMS and d['meta']==meta and d['rows']==grid()
    assert np.array_equal(ref,d['clean'])
    p=product(d['rows'])
    correct=np.c_[digits(p)+15,np.full(len(p),198)]
    valid=(ref==correct).all(1)
    out={}
    for t,phase in enumerate(('Hundreds','Tens')):
        o=d['queries'][t]
        pairs=plan(t)
        assert o['pairs']==pairs
        src,dst=np.array(pairs).T
        n,b=np.array(d['rows'])[src].T
        y=np.array(o['ids'])
        z=np.array(o['scores'])
        assert y.shape==(len(pairs),len(ARMS),2)
        assert z.shape==(*y.shape,10)and np.isfinite(z).all()
        for j in (ARMS.index('sham'),):
            assert np.array_equal(z[:,0],z[:,j])and np.array_equal(y[:,0],y[:,j])
        for name in ['M23','no_attention']:
            j=ARMS.index(name)
            assert np.array_equal(y[:,0,1],y[:,j,1])
            assert np.array_equal(z[:,0,1],z[:,j,1])
        for name in ['hold22','only22','no_attention']:
            j=ARMS.index(name)
            assert np.array_equal(z[:,ARMS.index('M20'),0],z[:,j,0])
        expected=correct[src,t:t+2]
        original=correct[dst,t:t+2]
        h,k=(expected-15).T
        assert np.array_equal(expected[:,0],original[:,0])
        ok=valid[src]&valid[dst]&(y[:,0]==original).all(1)&(y[:,1]==expected).all(1)
        side=k>=5
        valid_h=(h>=1)&(h<=8)
        group=(dst[:,None]==dst[None])&valid_h[:,None]&~side[:,None]&side[None]
        larger=(n[:,None]<n[None])&(b[:,None]>b[None])
        smaller=(n[:,None]>n[None])&(b[:,None]<b[None])
        phase_out=out[phase]=dict(total=len(pairs),eligible=count(ok),
             recipients=len(np.unique(dst[ok])),clean=count(valid[src]&valid[dst]),panels={})
        for label,direction in [('up',larger),('down',smaller),('all',larger|smaller)]:
            i,j=np.where(group&direction)
            assert np.all(p[src[i]]<p[src[j]]) and np.all(h[i]==h[j])
            assert np.array_equal(y[i,0],y[j,0]) and np.array_equal(z[i,0],z[j,0])
            good=ok[i]&ok[j]
            panel=phase_out['panels'][label]=dict(total=len(good),n=count(good),
                unique_donors=len(np.unique(np.r_[src[i[good]],src[j[good]]])),
                pairs_per_digit={str(r):count(good&(h[i]==r))for r in range(1,9)},
                recipients=len(np.unique(dst[i[good]])),results={})
            for index,name in enumerate(ARMS):
                score=z[:,index]
                # More support for the upper neighbor than the lower neighbor.
                def margin(ix):return score[ix,0,h[ix]+1]-score[ix,0,h[ix]-1]
                preference=margin(j)-margin(i)
                # Compare both donors on exactly the same two answer tokens.
                def choices(ix):return score[ix,1,k[j]]-score[ix,1,k[i]]
                after=choices(j)-choices(i)
                ids=y[:,index]
                a=(ids==expected).all(1)
                both=a[i]&a[j]
                kept=(ids[i,0]==expected[i,0])&(ids[j,0]==expected[j,0])
                assert (both<=kept).all()
                result=panel['results'][name]=dict(two=count(good&both),one=count(good&(a[i]|a[j])),
                    kept=count(good&kept),raw=count(both),changed=count(good&((ids[i,1]!=original[i,1])|(ids[j,1]!=original[j,1]))))
                for q,delta in [('current',preference),('following',after)]:
                    def stats(mask):
                        u=delta[mask]
                        return dict(n=len(u),positive=count(u>0),ties=count(u==0),negative=count(u<0),
                                    rate=float(((u>0)+.5*(u==0)).mean())if len(u)else None,
                                    mean=float(u.mean())if len(u)else None,median=float(np.median(u))if len(u)else None)
                    result[q]=stats(good)
                    result[q]['kept']=stats(good&kept)
                    result[q]['raw']=stats(np.ones(len(i),bool))
                    result[q]['by_digit']={str(r):stats(good&(h[i]==r))for r in range(1,9)}
    return out

def tables(results,table):
    txt={'recipient':'Base','donor':'Source','pair':'H7,H8','post16':'After B16','readout':'M20 readout',
      'orthogonal':'M20 rest','hold21':'Hold M21','hold22':'Hold three','only22':'Only three',
      'no_attention':'Cut all','heads22':'B22 heads','post20':'After B20','post22':'After B22'}
    rows=[]
    for name in ARMS:
        if name=='sham':continue
        row=[txt.get(name,name)]
        for t in results.values():
            q=t['panels']
            v=q['all']['results'][name]
            for stage in ('current','following'):
                row.extend(f"{q[d]['results'][name][stage]['rate']:.3f}"for d in ['up','down'])
                row.append(f"{v[stage]['mean']:.3f}")
            row.extend([v['kept'],v['two']])
        rows.append(row)
    table('remainder',rows)

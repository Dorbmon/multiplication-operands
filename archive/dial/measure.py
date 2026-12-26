"""Score a change in a single digit of an otherwise unchanged arithmetic prefix."""
import remainder_report
import hashlib,json,gzip
import numpy as np
from geometry import DATA,ROOT,PERIOD,arms,hypotheses,grid,development,product,digits,permutation,fit

def table(name,rows):
    text=''.join(' & '.join(str(i)for i in r)+r' \\'+'\n'for r in rows)
    (ROOT.parent/'tables'/('dial_'+name+'.tex')).write_text(text)

def count(x):return int(np.sum(x))
def within(x,h):
    r=x.copy()
    for d in np.unique(h):r[h==d]-=x[h==d].mean(0)
    return r
def score(v,estimate,mean,h):
    def sq(x):return float(np.square(x).sum())
    total=sq(v-mean)
    fit=1-sq(v-estimate)/total
    val=within(v,h)
    part=within(estimate,h)
    detail=1-sq(val-part)/sq(val)
    return dict(relative=fit,detail=detail,conditional_variance=sq(val)/total)
def compare(ok,h,side,hit):
    """Average within digit, weighting the two half-intervals equally."""
    bins={}
    rates=[]
    for d in np.unique(h[ok]):
        halves=[]
        v=ok&(h==d)
        for q in (False,True):
            s=v&(side==q)
            halves.append([count(s),count(hit&s)])
        bins[str(d)]=halves
        if all(n>0 for n,c in halves):
            rates.append(np.mean([c/n for n,c in halves]))
    return dict(by_digit=bins,classes=len(rates),balanced=float(np.mean(rates))if rates else None)

def evaluate(y,valid,train,V,U,p,t):
    test=~train
    q=p[test]
    h=digits(q)[:,t]
    size=PERIOD[t]//10
    keep=(y[:,0]==h+15)&valid[test]
    # Earlier tokens must stay valid under both signed changes.
    def allowed(s):
        return (q-s>=100)&(q+s<1000)&((q-s)//(size*10)==(q+s)//(size*10))
    normal=keep&allowed(size)
    side=q%size>=size/2
    R=V[:,t]
    W=R[test]
    Q=np.linalg.qr((U[1:]-U[:1]).T)[0]
    assert Q.shape==(896,9)
    results={}
    spec=arms()
    for name in hypotheses():
        _,fit0,ops=fit(train,R,U,p,t,name)
        r=results[name]={}
        if name!='read2':
            r['write']=score(W,fit0[test],R[train].mean(0),h)
            r['projected']=score(W@Q,fit0[test]@Q,R[train].mean(0)@Q,h)
            r['logit']=score(W@U.T,fit0[test]@U.T,R[train].mean(0)@U.T,h)
        for number,step in [('one',size),('half',size//2)]:
            if step==0:continue
            ok=keep&allowed(step)
            shift=step/size
            actual=np.array([y[:,spec.index([name,j*shift])]for j in (-1,1)])-15
            answers=np.array([digits(q+j*step)[:,t]for j in (-1,1)])
            hit=actual==answers
            dual=hit.all(0)
            reversed_hit=(actual[::-1]==answers).all(0)
            both_changed=(actual!=h).all(0)
            assert not np.any(dual&reversed_hit&ok)
            a=r[number]=dict(n=count(ok),minus=count(ok&hit[0]),plus=count(ok&hit[1]),both=count(ok&dual),
                  both_raw=count(allowed(step)&dual),raw=count(allowed(step)),
                  reverse=count(ok&reversed_hit),neither=count(ok&(actual==h).all(0)),two=count(ok&both_changed))
            if number=='one':
                labels=permutation(name)
                counter=np.array([np.argsort(labels)[(labels[h]+j)%10]for j in (-1,1)])
                assert np.array_equal(ok,normal)
                a['own']=count(keep&(actual==counter).all(0))
                a['circular']=count(keep&(actual==np.array([(h+j)%10 for j in (-1,1)])).all(0))
            else:
                assert np.array_equal(side[ok],(answers[0]==h)[ok])
                assert np.all((answers[0]!=answers[1])[ok])
                a['split']=[[count(ok&s),count(ok&s&dual)] for s in [~side,side]]
                a.update(compare(ok,h,side,dual))
    return dict(all=count(keep),methods=results)

def main():
    d=json.load(gzip.open(DATA/'predictions.json.gz'))
    assert d['rows']==grid() and d['plan']==arms() and d['meta']['model']=='Qwen/Qwen2.5-0.5B'
    train=development(grid())
    assert d['development']==train.tolist()and count(train)==215
    path=DATA/'ordinary.npz'
    assert d['features']==hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path,allow_pickle=False)as w:
        x=w['write'].astype(float)
        u=w['readout'].astype(float)
    assert x.shape==(613,3,896) and u.shape==(10,896)
    assert np.isfinite(x).all()and np.isfinite(u).all()
    numbers=product(grid())
    ref=np.array(d['ids'])
    target=np.column_stack([digits(numbers)+15,np.full(len(train),198)])
    valid=(ref==target).all(1)
    z=np.array(d['changes'])
    assert z.shape==(3,398,len(arms())) and np.array_equal(z[:,:,0],z[:,:,1])
    assert np.all(z>=0) and np.array_equal(d['errors'],(z[:,:,0]!=ref[~train,:3].T).sum(1))
    out=dict(identity=d['errors'],n=count(valid&~train),queries={})
    rows=[]
    tests=[]
    for t,label in enumerate(('Hundreds','Tens','Units')):
        val=out['queries'][label]=evaluate(z[t],valid,train,x,u,numbers,t)
        for name,m in val['methods'].items():
            first=m['one']
            a=[label,name,*[first[k]for k in ('n','minus','plus','both','reverse','neither','own')]]
            if 'half'in m:
                second=m['half']
                a+=[second['n'],second['both'],second['reverse'],f"{second['balanced']:.3f}"]
            else:a+=['--']*4
            tests.append(a)
            if name.startswith(('phase','bins')):
                rows.append([label,name,*[f"{m[k][v]:.3f}"for k in ('write','projected','logit')for v in ('relative','detail')]])
    table('fits',rows)
    table('shift',tests)
    if (DATA/'remainder.json.gz').exists():
        out['remainder']=remainder_report.measure(d['meta'],ref)
        remainder_report.tables(out['remainder'],table)
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('ordinary',out['n'],'replay disagreements',out['identity'])
if __name__=='__main__':main()

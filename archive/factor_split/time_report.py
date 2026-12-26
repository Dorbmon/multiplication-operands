"""Check direction, timing and gain controls in the native decoder."""
import numpy as np
from time_plan import ARMS,operators,specs
from split_plan import BATCH,STEPS,ROOT,DATA,SEEDS,TAGS,load,match,name,targets

def count(x):return int(np.count_nonzero(x))
def diagnostics(bases,fit):
    for field in ('meta','bs','steps','rate','rows','prefix','identity'):
        assert bases[field]==fit[field]
    span=np.asarray(bases['span'])
    assert set(fit['fits'])=={name(*w)for w in specs()if w[0]in ('gain','coded')}
    for k,v in fit['fits'].items():
        hist=np.asarray(v['history'])
        assert hist.shape==(STEPS,3)and np.isfinite(hist).all()and hist.min()>=0
        assert hist[:,2].max()<=1
        for key in ['before','after']:
            q=v[key]
            assert q['total']==6*BATCH and q['max']==q['mae']==q['mismatch']==0
        seed,off=map(int,k.split('_')[-2:])
        assert v['initial']==fit['fits'][name(k.split('_')[0],seed,1-off)]['initial']
        for which in ['initial','final']:
            g=np.asarray(v[which])
            if k.startswith('gain'):
                assert g.shape==(3,2)and np.all((g>=0)&(g<=1))
                if which=='initial':assert np.all(g==.5)
            else:
                assert g.shape==(3,2,64,4)and np.allclose(g.swapaxes(-2,-1)@g,np.eye(4),atol=1e-5)
                assert np.allclose(g.swapaxes(-1,-2)@span@span.T,g.swapaxes(-1,-2),atol=1e-6)
    delta=np.subtract.outer(np.arange(9),np.arange(9))
    t=np.asarray(bases['table'])
    d=(t[None]-t[:,None])[delta!=0]
    out={}
    for k,z in operators(bases,fit).items():
        v=z[delta!=0]
        a=d[:,None,None,:]
        frac=(v*a).sum((0,3))/(d*d).sum()
        proj=(v@span)@span.T
        perp=v-proj
        if not k.startswith('reflect'):assert np.abs(perp).max()<1e-5
        if k.startswith('coded')or k.startswith('gain'):
            loss=np.asarray(fit['fits'][k]['history'])
            out[k]=dict(fraction=frac.tolist(),loss0=float(loss[:10,0].mean()),
                        loss1=float(loss[-10:,0].mean()),digits=float(loss[-10:,2].mean()))
    return out

def evaluate(tag):
    old,t=load(tag),load('time_'+tag)
    for k,v in old.items():
        if k!='ids':assert t[k]==v
    fields=['clean']+[name('timed',s,j)+'_'+w for s in SEEDS for j in [0,1]for w in ('high','low')]
    for k in fields:assert t['ids'][k]==old['ids'][k]
    assert set(t['ids'])==set(fields)|{name(*a)+'_'+w for a in specs()for w in ('high','low')}
    n,b,d=np.asarray(t['rows']).T
    y=np.array([targets(*r)for r in t['rows']])
    ok=match(old['ids']['clean'],n*b)&match(old['ids']['target'],n*d)
    labels={tuple(r):i for i,r in enumerate(t['rows'])}
    rev=np.array([labels[i,k,j]for i,j,k in t['rows']])
    pairs=ok&ok[rev]&(b<d)
    left,ix=np.unique(n[ok],return_inverse=True)
    weights=np.random.default_rng(391105).multinomial(len(left),np.ones(len(left))/len(left),10000)
    sizes=np.bincount(ix)
    hits={}
    out=dict(eligible=count(ok),N=len(n),pairs=count(pairs),arms={},contrasts={})
    for s in SEEDS:
        for j in [0,1]:
            for key in ['rule5','timed',*ARMS]:
                label=name(key,s,j)
                if key=='rule5':x,u=[old['ids'][key+'_'+w]for w in ('high','low')]
                else:x,u=[t['ids'][label+'_'+w]for w in ('high','low')]
                for z in [x,u]:
                    v=np.asarray(z)
                    assert v.shape==(len(n),4)and v.dtype.kind=='i'and v.min()>=0
                def compare(off):
                    H=match(x,y[:,2+off*2])
                    L=match(u,y[:,3+off*2])
                    return H,L,H&L
                a,l,hit=compare(j)
                other=compare(1-j)[-1]
                assert not (hit&other).any()
                hits[label]=hit
                out['arms'][label]=dict(high=count(ok&a),low=count(ok&l),joint=count(ok&hit),raw=count(hit),
                         reciprocal=count(pairs&hit&hit[rev]),wrong=count(ok&other),labels=len(set(n[hit&ok])))
            base=hits[name('timed',s,j)]
            for variant in ['rule5',*ARMS]:
                v=hits[name(variant,s,j)]
                diff=base.astype(int)-v.astype(int)
                sums=np.bincount(ix,weights=diff[ok])
                item=out['contrasts'][name(variant,s,j)]=dict(gain=count(ok&(diff>0)),lost=count(ok&(diff<0)),
                        mean=float(diff[ok].mean()),interval=np.quantile((weights@sums)/(weights@sizes),[.025,.975]).tolist())
    return out

def study(bases,table,partial):
    if partial and not (DATA/'time_fits.json.gz').exists():return {}
    training=diagnostics(bases,load('time_fits'))
    output=dict(training=training,panels={})
    for tag in ('dev',*TAGS):
        if partial and not (DATA/('time_'+tag+'.json.gz')).exists():return output
        part=output['panels'][tag]=evaluate(tag)
        print(tag,'joint',[[part['arms'][name(key,s,0)]['joint']for s in SEEDS]for key in ('rule5','timed',*ARMS)])
    hist=[]
    for kind in ('gain','coded'):
        for off in [0,1]:
            for s in SEEDS:
                f=training[name(kind,s,off)]
                hist.append([kind.title(),s,off,*[f"{q:.3f}" for q in
                    [f['loss0'],f['loss1'],f['digits'],*np.ravel(f['fraction'])]]])
    table('gain_fit',hist)
    for off in [0,1]:
        entries=[]
        for key in ['rule5','timed',*ARMS]:
            for s in SEEDS:
                if key=='rule5'and s!=SEEDS[0]:continue
                r=[key.title(),s if key!='rule5'else '--']
                for part in output['panels'].values():
                    a=part['arms'][name(key,s,off)]
                    r.extend([a[k]for k in ('high','low','joint','reciprocal','raw','wrong')])
                entries.append(r)
        table('gain'+str(off),entries)
    return output

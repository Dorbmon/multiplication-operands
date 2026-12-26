"""Verify the projected right-value splits and rescore raw free generation."""
import json
import sys
import numpy as np

from split_plan import (SPECS,BATCH,ROOT,DATA,TAGS,SEEDS,PROMPTS,RATE,STEPS,cases,
                        codes,name,load,match,targets,basis_keys)

def count(mask):return int(np.count_nonzero(mask))

def table(key,rows):
    (ROOT.parent/'tables'/('factor_'+key+'.tex')).write_text(
        ''.join(' & '.join(map(str,r))+r' \\'+'\n'for r in rows))

def verify_train(train):
    assert train['prefix']==PROMPTS[0] and train['rows']==cases('dev')
    assert train['bs']==BATCH and train['rate']==RATE and train['steps']==STEPS
    assert len(train['identity'])==2
    assert train['meta']['model']=='Qwen/Qwen2.5-0.5B'
    for v in train['identity']:
        assert v['total']==6*len(train['rows']) and v['equal'] and v['max']==v['mae']==v['mismatch']==0
    basis=np.array(train['span'])
    code=np.array(train['table'])
    assert code.shape==(9,64)and basis.shape==(64,8)
    assert np.allclose(basis.T@basis,np.eye(8),atol=2e-6)
    x=code-code.mean(0)
    assert np.allclose(x@basis@basis.T,x,atol=1e-5)
    assert set(train['fits'])=={name(*k)for k in basis_keys()}
    # Average energy available to each head over all ordered digit pairs.
    delta=code[:,None,:]-code[None,:,:]
    delta=delta[~np.eye(9,dtype=bool)]
    out={}
    for group,seed,off in basis_keys():
        k=name(group,seed,off)
        v=train['fits'][k]
        assert v['initial']==train['fits'][name(group,seed,1-off)]['initial']
        for stage in ['before','after']:
            ck=v[stage]
            assert ck['total']==BATCH*6 and ck['max']==ck['mae']==ck['mismatch']==0
        t,h,n,r=SPECS[group]
        hist=np.asarray(v['history'])
        assert hist.shape==(STEPS,3)and np.isfinite(hist).all()and hist.min()>=0
        assert hist[:,2].max()<=1
        stats={}
        for which in ['initial','final']:
            q=np.array(v[which])
            assert q.shape==(t,h,64,r)
            p=q@q.swapaxes(-1,-2)
            assert np.allclose(q.swapaxes(-1,-2)@q,np.eye(r),atol=1e-5)
            high=delta@p
            low=delta-high
            assert np.max(np.abs((high*low).sum(-1))/np.sum(delta*delta,-1))<2e-5
            energy=np.sum(high**2,axis=(-2,-1))/np.sum(delta**2)
            stray=np.sum((high-high@basis@basis.T)**2,axis=(-2,-1))/np.sum(high**2,axis=(-2,-1))
            if n==8:assert stray.max()<1e-10
            stats[which]=dict(fraction=energy.tolist(),outside=stray.tolist())
        out[k]=dict(start=float(hist[:10,0].mean()),end=float(hist[-10:,0].mean()),
                    gradient=float(hist[-1,1]),accuracy=float(hist[-10:,2].mean()),**stats)
    return out

def evaluate(train,tag):
    t=load(tag)
    assert t['prefix']==PROMPTS[int(tag=='alternate')]and t['tag']==tag and t['meta']==train['meta']
    ps=cases('dev'if tag=='dev'else'test')
    assert t['rows']==ps
    ix={tuple(r):i for i,r in enumerate(ps)}
    rev=np.asarray([ix[n,d,b]for n,b,d in ps])
    n,b,d=np.array(ps).T
    y=np.asarray([targets(*r)for r in ps])
    enc=codes(ps)
    assert (y>=100).all()and (y<=999).all()
    assert (enc[:,:,2][:,0]!=enc[:,:,2][:,1]).all()
    assert (np.diff(np.sort(enc[:,:,1]),axis=1)>0).all()
    for i in (0,2,4):assert np.array_equal(y[rev,i],y[:,i+1])
    ids={k:np.array(z)for k,z in t['ids'].items()}
    keys={name(*k)for k in basis_keys()}|{name(z,s,'random')for z in SPECS for s in SEEDS}
    keys|={'head7','head8','rule0','rule3','rule5','rule12','rule15'}
    assert set(ids)=={'clean','target','all','half','null'}|{k+'_'+w for k in keys for w in ('high','low')}
    for v in ids.values():
        assert v.shape==(len(n),4) and v.dtype.kind=='i'and (v>=0).all()
    for k,l in [('null','clean'),('rule0_high','clean'),('rule0_low','all'),('head7_high','head8_low'),('head7_low','head8_high')]:
        assert np.array_equal(ids[k],ids[l])
    ok=match(ids['clean'],y[:,0])&match(ids['target'],y[:,1])
    allok=match(ids['all'],y[:,1])
    pairs=ok&ok[rev]&(b<d)
    data=dict(n=len(n),eligible=count(ok),pairs=count(pairs),clusters=len(set(n[ok])),
              clean=count(match(ids['clean'],y[:,0])),target=count(match(ids['target'],y[:,1])),
              all=count(allok&ok),raw_all=count(allok),arms={},comparisons={})
    perf={}
    for k in sorted(keys|{'half'}):
        H,L=[ids[k+'_'+w]if k!='half'else ids[k] for w in ('high','low')]
        both={}
        for s in (0,1):
            h,l=2+s*2,3+s*2
            hi=match(H,y[:,h])
            lo=match(L,y[:,l])
            joint=hi&lo
            through=(H[:,:2]==enc[:,h,:2]).all(1)&(L[:,:2]==enc[:,l,:2]).all(1)
            assert not (joint&~through).any()
            perf[k,s]=joint
            both[str(s)]=dict(high=count(ok&hi),low=count(ok&lo),joint=count(ok&joint),
                          two=count(ok&through),raw=count(joint),reciprocal=count(pairs&joint&joint[rev]),
                          among_full=count(joint&ok&allok),labels=len(set(n[ok&joint])),
                          high_old=count(ok&match(H,y[:,0])),low_old=count(ok&match(L,y[:,0])),
                          high_new=count(ok&match(H,y[:,1])),low_new=count(ok&match(L,y[:,1])))
        assert not (perf[k,0]&perf[k,1]).any()
        data['arms'][k]=both
    ns,which=np.unique(n[ok],return_inverse=True)
    sizes=np.bincount(which)
    draws=np.random.default_rng(37050).multinomial(len(ns),np.ones(len(ns))/len(ns),10000)
    for s in SEEDS:
        a=name('ambient',s,0)
        alt=name('ambient',s,1)
        for key,ref in [('rule5',perf['rule5',0]),('random',perf[name('ambient',s,'random'),0]),
                        ('shifted',perf[alt,1]),('wrong',perf[a,1])]:
            diff=perf[a,0][ok].astype(int)-ref[ok].astype(int)
            sums=np.bincount(which,weights=diff)
            data['comparisons'][a+'-'+key]=dict(gains=count(diff>0),losses=count(diff<0),
                      interval=np.quantile((draws@sums)/(draws@sizes),[.025,.975]).tolist())
    return data

def tables(training,panels):
    rows=[]
    for spec,seed,offset in basis_keys():
        v=training[name(spec,seed,offset)]
        power=np.array(v['final']['fraction'])
        stray=np.array(v['final']['outside'])
        rows.append([spec.title(),seed,offset]+[f"{u:.3f}"for u in
                    [v['start'],v['end'],v['accuracy'],power.min(),power.max(),stray.mean()]])
    table('fits',rows)
    if len(panels)<3:return
    def scores(k,offset):
        row=[]
        for o in panels.values():
            v=o['arms'][k]
            a,b=v[str(offset)],v[str(1-offset)]
            row+=[a[x]for x in ('high','low','joint','reciprocal','raw')]+[b['joint']]
        return row
    values=[]
    for k in ['rule0','rule3','rule5','rule12','rule15','head7','head8','half']:
        values.append([k,'--',0]+scores(k,0))
    for spec in SPECS:
        for seed in SEEDS:
            values.append([spec.title(),seed,'--']+scores(name(spec,seed,'random'),0))
    table('controls',values)
    entries=[]
    for spec,s,off in basis_keys():
        entries.append([spec.title(),s,off]+scores(name(spec,s,off),off))
    table('answers',entries)

def main(partial=False):
    a=load('bases')
    train=verify_train(a)
    results={}
    for tag in ('dev',*TAGS):
        if partial and not (DATA/(tag+'.json.gz')).is_file():continue
        t=results[tag]=evaluate(a,tag)
        print(tag,t['n'],t['eligible'],t['pairs'],t['all'])
        for spec in SPECS:
            print(spec,[[t['arms'][name(spec,s,off)][str(off)]['joint']for s in SEEDS]for off in (0,1)])
    tables(train,results)
    from time_report import study
    controls=study(a,table,partial)
    (ROOT/'results.json').write_text(json.dumps(dict(training=train,panels=results,controls=controls),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main('--partial'in sys.argv)

"""Digit-conditioned reconstruction of a single MLP activation, including controls."""
import gzip,json
import numpy as np
from plan import DATA,ROOT,Fit,DIM,within
from receiver_plan import rows,target,READ
from alphabet import centers,compress
from mix_plan import TRAIN,decode
from template_plan import HEADS,predict,compact,choices,interventions
from short_report import collect
from depth_report import count

def compare(z,ref):
    assert z.shape==ref.shape and np.isfinite(z).all()and np.isfinite(ref).all()
    r=float(np.corrcoef(z,ref)[0,1])if np.ptp(z)>1e-9 else None
    s=np.mean((ref-np.mean(ref))**2)
    return dict(n=len(z),corr=r,bias=float(np.mean(z-ref)),mae=float(np.abs(z-ref).mean()),
            rmse=float(np.mean((z-ref)**2)**.5),r2=float(1-np.mean((z-ref)**2)/s))

def outcomes(P,ref,bank,fit,alpha,hist=None):
    k='native' if hist else 'test'
    x=np.array(P['rows'])
    assert P['rows']==ref['rows']==list(map(list,rows(k)))
    assert P['prefix']==ref['prefix']
    n,b=x[:,:2].T
    G=P['groups']
    R=ref['groups']
    old=np.vstack([g['old']for g in G])
    a=np.concatenate([g['reference'] for g in G])
    cur='base' if hist else 'right'
    for g,d in zip(G,R,strict=True):
        for field in ('ids','logits'):assert g[field]['baseline']==d[field][cur]
        assert g['reference']==(d['z'] if hist else d['scalar']['right'])
    h=np.array([y[0]-15 for g in G for y in g['ids']['baseline']])
    expected=target(n*b)
    if hist:
        assert P['prefix']==hist['prefix']
        p=n*b
        truth=p//100
        t=p//10%10
        choices_z=choices(bank,old,h)
        choices_z['correct']=predict(bank,old,truth)
        goal=expected
        clean=np.vstack([d['ids'][cur]for d in R])
        source=a
    else:
        d=x[:,2]
        goal=target(n*d)
        states={name:np.vstack([g['states'][name]for g in G])for name in ('four','full','mean','reverse')}
        # Check the projected mean, the four possible symbols and their signs.
        mu=compact(fit.center[h]*fit.scale)
        beta=compact(fit.betas['p'][h]*fit.scale)
        coef=((states['full']-mu)*beta).sum(1)/(beta*beta).sum(1)
        levels=compress(alpha,coef,2)
        for label,value in zip(('mean','four','reverse'),(0,levels,-levels)):
            assert np.allclose(states[label],mu+beta*np.asarray(value).reshape(-1,1),rtol=1e-9,atol=1e-9)
        choices_z=interventions(bank,old,h,states,a)
        clean=np.vstack([g['clean']for g in R])
        correct=np.vstack([g['target']for g in R])
        source=np.concatenate([g['scalar']['four']for g in R])
    assert np.array_equal(clean[:,0],h+15)
    ok=(clean==expected).all(1)
    if not hist:ok&=(correct==goal).all(1)
    y,l=collect(G,['baseline',*choices_z],len(n))
    wrong=clean[:,0]!=expected[:,0]
    out=dict(N=len(n),n=count(ok),first_errors=count(wrong),baseline=compare(a[ok],source[ok]),scores={})
    for name,pred in choices_z.items():
        assert np.allclose(pred,np.concatenate([g['candidates'][name]for g in G]),atol=1e-10,rtol=1e-10)
    choices_z['baseline']=a
    match={k:(v==goal).all(1)for k,v in y.items()}
    for name,pred in choices_z.items():
        hit=match[name]
        scores=out['scores'][name]=dict(measured=compare(pred[ok],source[ok]),raw=count(hit),
             hit=count(hit&ok),gained=count(ok&hit&~match['baseline']),lost=count(ok&~hit&match['baseline']),
             tens=count(ok&(y[name][:,1]==goal[:,1])),
             suffix=count(wrong&(y[name][:,1:]==goal[:,1:]).all(1)))
        if hist:
            hi=(truth>=2)&(truth<=7)&ok
            assert count(hi)>0
            I,J=np.where(ok[:,None]&ok[None]&(h[:,None]==h[None])&(t[:,None]<t[None]))
            delta=pred[I]-pred[J]
            scores.update(order=float(np.mean((delta>0)+.5*(delta==0))),pairs=len(I),
                     all=compare(pred,a),center=compare(within(pred[ok],h[ok]),within(a[ok],h[ok])))
            if name=='correct':continue
            obs=[np.concatenate([g[c]['z']for g in hist['groups']])[hi]for c in ('higher','lower')]
            delta=obs[0]-obs[1]
            estimate=delta if name=='baseline'else (predict(bank,old[hi],h[hi]+1,name)-predict(bank,old[hi],h[hi]-1,name))
            scores.update(adjacent=compare(estimate,delta),rises=count(estimate>0),
                          mean_rise=float(estimate.mean()))
        else:
            scores['change']=compare((pred-a)[ok],(source-a)[ok])
            scores['sign']=count(ok&((pred-a)*(d-b)<0))
    return out

def evaluate(table):
    a,t,h,d,q=[json.load(gzip.open(DATA/(name+'.json.gz')))for name in ('template','short','history','original','query')]
    assert a['meta']==t['meta']==h['meta']==d['meta']==q['meta']and a['bs']==t['bs']==100
    assert a['train']==t['train']==list(map(list,TRAIN)) and a['idx']==t['first']==3533
    assert set(HEADS)==set(READ)|set(q['choice']['heads'])
    train=decode(d['training'],215,DIM)
    fit=Fit(TRAIN,train)
    alpha=centers(train)
    bank=a['bank']
    assert np.array_equal(bank['mean'],compact(train).mean(0))
    z,e=[np.asarray(a['observed'][k])for k in ('z','error')]
    assert z.shape==e.shape==(215,9)
    result=dict(development=compare((z+e).ravel(),z.ravel()),panels={})
    for key in ('original','new','fresh'):
        for mode in ('native','test'):
            name=key+'_'+mode
            panel=outcomes(a['panels'][name],t['results'][name],bank,fit,alpha,h['panels'][key]if mode=='native'else None)
            result['panels'][name]=panel
    rows1=[]
    rows2=[]
    labels=dict(baseline='Base',full='Both',value='V only',key='K only',flat='Neither',correct='True digit')
    for key in ('original','new','fresh'):
        for k,label in labels.items():
            s=result['panels'][key+'_native']['scores'][k]
            c=s['measured']
            vals=['--','--']if k=='correct'else[s['rises'],f"{s['mean_rise']:.2f}"]
            rows1.append([key.title(),label,'--'if s['center']['corr']is None else f"{s['center']['corr']:.3f}",
              f"{c['mae']:.2f}",f"{s['order']:.3f}",*vals,s['tens'],s['hit'],s['raw'],s['suffix']])
    names=dict(baseline='Right alone',four='Four',key='K only',value='V only',flat='Neither',
               full='Continuous',mean='Center',reverse='Reversed')
    for change in (False,True):
        for k,label in names.items():
            if change and k in ('baseline','flat'):continue
            row=[('Add ' if change else '')+label]
            for key in ('original','new','fresh'):
                s=result['panels'][key+'_test']['scores'][('change_' if change else '')+k]
                row.extend([f"{s['measured']['mae']:.2f}",s['sign'],s['hit'],s['raw'],s['lost']])
            rows2.append(row)
    table('template',rows1)
    table('template_edit',rows2)
    (ROOT/'template.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result

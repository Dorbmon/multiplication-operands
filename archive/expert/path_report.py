"""Compute contributions of subsequent blocks and predicted logit effects."""
import numpy as np
import json,sys
from plan import table,unpack,PROMPTS,grid,pairs,development,summary,SEEDS,ROOT,DATA
from path_plan import pieces,project,NAMES,responses,DIRECTIONS
from measure import rows,count

def evaluate(k,reference,lead):
    prior=table(k)
    data=table('path_'+k)
    assert data['source']==k and data['sites']==list(NAMES)
    assert data['meta']==prior['meta'] and data['bs']==prior['bs']
    assert data['map']==reference and data['n_dev']==215
    mean=np.asarray(reference)
    z=unpack(prior['obs']['z'])
    facts=np.asarray(grid())
    p=facts.prod(1)
    h=p//100
    ix=pairs()
    a,b=ix.T
    dig=np.asarray(data['meta']['digits'])
    trial=data['profile']
    freeze=data['freeze']
    sub=data['proj']
    n=len(a)
    ids=np.arange(n)
    clean=np.asarray(prior['obs']['native'])==dig[h]
    ok=clean[a]&clean[b]
    assert (ok[::2]==ok[1::2]).all()
    left,inv=np.unique(facts[a[ok],0],return_inverse=True)
    w=np.random.default_rng(7736).multinomial(len(left),np.ones(len(left))/len(left),10000)
    denom=w@np.bincount(inv)
    def ci(v):
        val=np.bincount(inv,weights=v[ok])
        return np.quantile((w@val)/denom,[.025,.975]).tolist()
    def verify(dataset,expected):
        assert set(dataset['ids'])==set(dataset['scores'])==set(expected)
        if isinstance(expected,dict):
            assert set(dataset['summary'])==set(expected)
            for key,s in summary(expected).items():
                q=dataset['summary'][key]
                assert abs(s['changed']-q['changed'])<=1
                for t in ['rms','norm','absolute']:assert np.isclose(s[t],q[t],rtol=1e-5,atol=1e-7)
        for r in dataset['ids']:
            token=np.asarray(dataset['ids'][r])
            y=np.asarray(dataset['scores'][r])
            pos=token.shape
            assert pos==((n,15)if dataset is trial else (n,))
            assert token.min()>=0 and y.shape==(*pos,10)and np.isfinite(y).all()
            isdigit=np.isin(token,dig)
            assert np.array_equal(token[isdigit],dig[y.argmax(-1)[isdigit]])
    verify(freeze,[*responses()[1],'direct','indirect'])
    proposals=project(z,p,ix,mean)
    verify(sub,proposals)
    verify(trial,pieces(z,ix,lead))
    for key in ('ids','scores'):
        for lbl in ('same','full'):
            assert sub[key][lbl]==freeze[key][lbl]==prior['pairs'][key][lbl]
        for lbl in ('same','full','leading','remove'):
            assert np.array_equal(np.array(trial[key][lbl])[:,-1],prior['pairs'][key][lbl])
        assert np.array_equal(np.array(trial[key]['full'])[:,0],freeze[key]['frozen'])
        assert np.array_equal(np.asarray(trial[key]['same']),np.repeat(np.asarray(freeze[key]['same'])[:,None],15,axis=1))
    base=dig[h[a]]
    target=dig[h[b]]
    def margin(v):
        v=np.asarray(v)
        assert len(v)==n and v.shape[-1]==10
        return v[ids,...,h[b]]-v[ids,...,h[a]]
    m0=margin(freeze['scores']['same'])
    full=margin(freeze['scores']['full'])-m0
    hit=np.asarray(freeze['ids']['full'])==target
    def score(y,scores):
        y=np.asarray(y)
        v=margin(scores)-m0
        x=y==target
        both=x[::2]&x[1::2]
        return dict(way=count(ok&x),joint=count(ok[::2]&both),kept=count(ok&x&hit),
              base=count(ok&(y==base)),margin=float(v[ok].mean()),gap=ci(v-full),raw=count(both))
    def group(d):
        return {i:score(y,d['scores'][i])for i,y in d['ids'].items()}
    result=dict(eligible=count(ok),pairs=count(ok[::2]),left=len(left),freeze=group(freeze),projection=group(sub),
                interactions={},errors={},distance={},energy={})
    limited=ok&(h[a]!=8)&(h[b]!=8)
    low=result['without8']=dict(n=count(limited),pairs=count(limited[::2]),arms={})
    assert np.array_equal(limited[::2],limited[1::2])
    for dataset,arms in [(prior['pairs'],['full','leading','leading_size','remove','remove_size']),
                         (sub,['refit','refit_size','residual','residual_size'])]:
        for name in arms:
            alt=np.array(dataset['ids'][name])==target
            v=margin(dataset['scores'][name])-m0
            low['arms'][name]=dict(way=count(limited&alt),joint=count(limited[::2]&alt[::2]&alt[1::2]),
                 margin=float(v[limited].mean()))
    for key,x in proposals.items():
        result['energy'][key]=float(np.sum((x-z[a])**2)/np.sum((z[a]-z[b])**2))
    mt={l:margin(x)for l,x in trial['scores'].items()}
    pairspec={'digit':('leading','remove'),'gain':('gain','other')}
    pairspec.update({'random'+str(i):('random'+str(i),'reverse'+str(i))for i in range(len(SEEDS))})
    assert np.array_equal(mt['same'],np.repeat(m0[:,None],15,axis=1))
    interaction={}
    for label,(i,j)in pairspec.items():
        combined=(mt[i]+mt[j]-2*mt['same'])
        v=interaction[label]=mt['full']-mt['same']-combined
        result['interactions'][label]=dict(
            first=(mt[i]-mt['same'])[ok].mean(0).tolist(),
            second=(mt[j]-mt['same'])[ok].mean(0).tolist(),
            sum=combined[ok].mean(0).tolist(),gap=v[ok].mean(0).tolist(),
            interval=ci(v[:,-1]),opposite=count(ok&(v[:,-1]<0)))
    noise=np.mean([v for key,v in interaction.items()if key.startswith('random')],axis=0)
    result['paths']=[]
    for i in range(15):
        gap=interaction['digit'][:,i]
        delta=gap if i==0 else gap-interaction['digit'][:,i-1]
        f=np.array(trial['ids']['full'])[:,i]
        result['paths'].append(dict(stage=(['M32']+list(NAMES))[i],hit=count(ok&(f==target)),
            full=float((mt['full']-mt['same'])[ok,i].mean()),gap=float(gap[ok].mean()),
            step=float(delta[ok].mean()),interval=ci(delta),gain=float(interaction['gain'][ok,i].mean()),
            noise=float(noise[ok,i].mean()),versus_noise=ci(gap-noise[:,i])))
    assert np.allclose(mean.mean(0),0,atol=1e-6)
    global_map=margin((z[b]-z[a])@mean.T)
    local_map=margin(data['direct_prediction'])
    assert np.allclose(global_map[::2],global_map[1::2])
    direct=margin(freeze['scores']['direct'])-m0
    for cause,q in [('full',full),('direct',direct),('frozen',margin(freeze['scores']['frozen'])-m0)]:
        data={}
        for key,r in [('mean',global_map),('local',local_map),('direct',direct)]:
            assert np.isfinite(r).all()
            data[key]=dict(rmse=float(np.mean((r[ok]-q[ok])**2)**.5),mean=float(r[ok].mean()),
                          corr=float(np.corrcoef(r[ok],q[ok])[0,1]),truth=float(q[ok].mean()))
        result['errors'][cause]=data
    for gap in range(1,8):
        g=ok&(abs(h[b]-h[a])==gap)
        assert g.any()
        result['distance'][str(gap)]=dict(n=count(g),hit=count(g&hit),
            native=float(m0[g].mean()),avg=float(global_map[g].mean()),local=float(local_map[g].mean()),
            delta=float(full[g].mean()),direct=float(direct[g].mean()),
            digit=float(interaction['digit'][g,-1].mean()))
    return result

def fmt(x):return f'{x:.2f}'
def save(result):
    r=list(result.values())
    a=[]
    for key in r[0]['freeze']:
        name=key.replace('without_','Hold ').replace('only_','Only ')
        if name==key:name=name.title()
        row=[name]
        for t in r:
            s=t['freeze'][key]
            row+=[s[q]for q in ['way','joint','kept','base']]+[fmt(s['margin'])]
        a.append(row)
    rows('paths',a)
    a=[]
    for output in ('direct','frozen','full'):
        for origin in ('mean','local','direct'):
            if output=='direct' and origin=='direct':continue
            line=[output.title(),origin.title()]
            for t in r:
                z=t['errors'][output][origin]
                line.extend(f"{z[q]:.3f}" for q in ('truth','mean','rmse','corr'))
            a.append(line)
    rows('direct',a)
    a=[]
    for key in ('same','full',*DIRECTIONS):
        row=[key.title()]
        for t in r:
            q=t['projection'][key]
            sized=t['projection'].get(key+'_size')
            row+=[f"{t['energy'][key]:.3f}",q['way'],q['joint'],q['kept'],fmt(q['margin'])]
            row+=[sized['way'],sized['joint']]if sized else ['--','--']
        a.append(row)
    rows('readout',a)
    a=[]
    for k,name in [('full','All'),('leading','Seven'),('remove','Omit seven'),
                   ('refit','Six'),('residual','Omit six')]:
        row=[name]
        for t in r:
            q=t['without8']['arms']
            z=q[k]
            row+=[z['way'],z['joint'],fmt(z['margin'])]
            row+=([q[k+'_size']['way'],q[k+'_size']['joint']]if k!='full'else ['--','--'])
        a.append(row)
    rows('without8',a)
    a=[]
    for gap in range(1,8):
        row=[gap]
        for t in r:
            q=t['distance'][str(gap)]
            row+=[q['n'],q['hit']]+[fmt(q[key])for key in ('native','avg','local','direct','delta','digit')]
        a.append(row)
    rows('gap',a)
    a=[]
    for stage in range(15):
        row=[r[0]['paths'][stage]['stage']]
        for t in r:
            v=t['paths'][stage]
            row+=[v['hit']]+[fmt(v[key])for key in ['full','gap','step']]+[fmt(x)for x in v['interval']]
            row+=[fmt(v[key])for key in ['gain','noise']]
        a.append(row)
    rows('profile',a)

def main(partial=False):
    original=table('path_original')
    leading=development(unpack(table('original')['obs']['z']))['axes']['leading']
    output={}
    for k in PROMPTS:
        if partial and not (DATA/('path_'+k+'.json.gz')).is_file():continue
        t=output[k]=evaluate(k,original['map'],leading)
        print(k,t['eligible'],'full, frozen, all mlp, all attn, only direct, indirect',flush=True)
        print([t['freeze'][m]['way']for m in ('full','frozen','mlp','attention','direct','indirect')])
        print('projection',[t['projection'][m]['way']for m in ('span','rest','line','side')])
        print('steps',[(q['stage'],round(q['step'],2))for q in t['paths']])
    if len(output)==2:save(output)
    (ROOT/'path_results.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main('--partial'in sys.argv)

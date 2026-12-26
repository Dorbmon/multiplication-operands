"""Audit expert 135 first-digit effects and rebuild diagnostic tables without inference."""
import json,sys
import numpy as np
from plan import (SITE,EXPERT,ROOT,DATA,DEV,SEEDS,NAMES,SIZES,PROMPTS,grid,new_pairs,pairs,blocks,
                 variants,summary,unpack,development,table,rounded,load)
from decompose import outcomes,exchange,compute

def count(q):return int(np.count_nonzero(q))
def rows(name,data):
    path=ROOT.parent/'tables'/('expert_'+name+'.tex')
    path.write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n'for row in data))

def validate(raw,key,fit):
    assert raw['meta']==dict(load('q4_dev')['meta'],prefix=PROMPTS[key])and raw['site']==SITE and raw['expert']==EXPERT
    assert raw['prefix']==PROMPTS[key] and raw['facts']==list(map(list,grid()))
    assert raw['ranking']==fit['rank']and raw['support']==fit['support']
    assert raw['contrasts']==list(map(list,new_pairs()))
    ref=raw['obs']
    digits=np.array(raw['meta']['digits'])
    prods=np.asarray(grid()).prod(1)
    def verify(y,l):
        assert l.shape==(len(y),10)and np.isfinite(l).all() and y.ndim==1
        only=np.isin(y,digits)
        assert np.array_equal(digits[l[only].argmax(1)],y[only])
    orig=np.array(ref['native'])
    orig_l=np.array(ref['digits'])
    verify(orig,orig_l)
    assert orig.shape==prods.shape
    ix=np.asarray(ref['index'])
    w=np.asarray(ref['weight'])
    assert ix.shape==w.shape==(len(prods),8)
    assert np.all(np.diff(np.sort(ix,1),axis=1)>0) and ix.min()>=0 and ix.max()<256
    assert np.allclose(w.sum(1),1,atol=.005)and w.min()>0
    assert np.all(np.diff(w,axis=1)<=0)
    selected=(ix==EXPERT).any(1)
    present=(w*(ix==EXPERT)).sum(1)
    z,g,u=[unpack(ref[k])for k in ('z','g','u')]
    assert np.array_equal(rounded(g*u),z)
    for a in (z,g,u):assert np.array_equal(a,rounded(a))
    p=pairs()
    jobs={'pairs':(p[:,0],variants(z,g,u,fit,p))}
    if key=='original':
        rect,cross=blocks()
        jobs['rect']=(rect[:,3],outcomes(ref,rect))
        jobs['cross']=(cross[:,0,3],exchange(ref,cross))
    for task,(i,expected) in jobs.items():
        d=raw[task]
        measured=summary(expected)
        assert set(measured)==set(d['summary'])==set(d['ids'])==set(d['scores'])
        for name,s in measured.items():
            # Independent platforms can round a small number of near-ties
            # differently after the SVD. Check the actual norms and counts.
            r=d['summary'][name]
            assert abs(r['changed']-s['changed'])<=1
            for q in ['rms','norm','absolute']:assert np.isclose(r[q],s[q],rtol=1e-5,atol=1e-7)
            ids,scores=[np.array(d[k][name])for k in ('ids','scores')]
            assert len(ids)==len(i)
            verify(ids,scores)
            keep=(~selected[i])|((rounded(expected[name])==z[i]).all(1))
            assert np.array_equal(ids[keep],orig[i[keep]])
            assert np.array_equal(scores[keep],orig_l[i[keep]])
    return z,present,orig,orig_l,digits,prods

def classification(fit,z,h,ok):
    y=fit['centers']
    relative=z[:,None]-y
    pred=np.linalg.norm(relative,axis=2).argmin(1)+1
    return dict(n=count(ok),hit=count(ok&(pred==h)),counts=np.bincount(h[ok],minlength=9)[1:].tolist(),
         by_h=np.bincount(h[ok&(pred==h)],minlength=9)[1:].tolist())

def pair_score(raw,z,prob,pred,l,digits,p,fit):
    direction=pairs()
    i,j=direction.T
    assert np.array_equal(i[::2],j[1::2]) and np.array_equal(i[1::2],j[::2])
    h=p//100
    left=np.asarray(grid())[i,0]
    assert (h[i]!=h[j]).all()and np.all(~np.isin(left//10,list(DEV)))
    ok=(pred[i]==digits[h[i]])&(pred[j]==digits[h[j]])
    assert np.array_equal(ok[::2],ok[1::2])
    active=ok[::2]
    mask=~np.isin(np.asarray(grid())[:,0]//10,list(DEV))
    a=dict(total=len(i)//2,pairs=count(active),left=len(set(left[ok])),answers=count(mask&(digits[h]==pred)),
           active=count(mask&(prob>0)),both_selected=count(active&(prob[i[::2]]>0)&(prob[j[::2]]>0)),
           average=float(np.mean(prob[mask])),N=count(mask),n_selected=count(prob>0),
           nearest=classification(fit,z,h,mask),support=fit['support'],arms={},comparisons={})
    def margin(v):
        t=np.arange(len(i))
        return v[t,h[j]]-v[t,h[i]]
    ref=margin(l[i])
    game={}
    for k,val in raw['pairs']['ids'].items():
        y=np.asarray(val)
        scores=np.asarray(raw['pairs']['scores'][k])
        alt=y==digits[h[j]]
        base=y==digits[h[i]]
        change=margin(scores)-ref
        joint=game[k]=alt[::2]&alt[1::2]
        a['arms'][k]=dict(way=count(ok&alt),joint=count(active&joint),raw=count(joint),base=count(base&ok),
                margin=float(change[ok].mean()),strength=raw['pairs']['summary'][k]['norm'],
                hit_both=count(active&joint&(prob[i[::2]]>0)&(prob[j[::2]]>0)))
    a['energy']={}
    diff=z[j]-z[i]
    for name,basis in fit['axes'].items():
        q=np.sum((diff@basis)**2)/np.sum(diff**2)
        a['energy'][name]=float(q)
    orig=game['full']
    for name,x in game.items():
        a['arms'][name]['kept']=count(active&orig&x)
    ns,ix=np.unique(left[::2][active],return_inverse=True)
    weights=np.random.default_rng(721439).multinomial(len(ns),np.ones(len(ns))/len(ns),10000)
    for u,v in [('leading','full'),('leading','remove'),('leading','pc'),('gate','up'),('leading_size','remove_size')]:
        diff=(game[u].astype(int)-game[v].astype(int))[active]
        a['comparisons'][u+'-'+v]=dict(gain=count(diff>0),lost=count(diff<0),
                    interval=np.quantile((weights@np.bincount(ix,weights=diff))/(weights@np.bincount(ix)),[.025,.975]).tolist())
    return a

def interaction(raw,z,prob,pred,l,digits,p):
    rect,cross=blocks()
    h=p//100
    native=pred==digits[h]
    clean=native[rect].all(1)
    info=dict(N=len(rect),n=count(clean),active=count(clean&(prob[rect[:,3]]>0)),norms={},arms={})
    v=compute(raw['obs'],rect)
    delta=v['whole']-v['O']
    def mag(x):return float(np.linalg.norm(x[clean])/np.linalg.norm(delta[clean]))
    for key in ['C','D','A','error']:info['norms'][key]=mag(v[key])
    info['norms']['bf16']=mag(v['whole']-v['old'])
    for k,y in raw['rect']['ids'].items():
        result=np.asarray(y)[:,None]==digits[h[rect]]
        assert np.all(result.sum(1)<=1)
        info['arms'][k]=dict(zip(['B','L','R','J'],result[clean].sum(0).tolist()),raw=count(result[:,3]))
    f=cross[:,0,3]
    g=cross[:,1,3]
    base,goal=digits[h[f]],digits[h[g]]
    assert (base!=goal).all()
    assert np.array_equal(f[::2],g[1::2])and np.array_equal(g[::2],f[1::2])
    assert np.array_equal(h[cross[:,0,:3]],h[cross[:,1,:3]])
    ok=native[f]&native[g]
    strict=native[cross[:,:2]].all((1,2))
    out=dict(N=len(f)//2,n=count(ok)//2,both=count(ok[::2]&(prob[f[::2]]>0)&(prob[g[::2]]>0)),
            strict=count(strict)//2,arms={})
    for k,y in raw['cross']['ids'].items():
        y=np.asarray(y)
        win=y==goal
        joint=win[::2]&win[1::2]
        out['arms'][k]=dict(way=count(win&ok),joint=count(ok[::2]&joint),raw=count(joint),
                     strict=count(joint&strict[::2]),base=count((y==base)&ok))
    return dict(rectangle=info,exchange=out)

def report(t):
    x=t['interaction']
    a=x['rectangle']
    b=x['exchange']
    names=dict(same='Native',old='Base',left='Left',right='Right',add='Sum',mixed='Sum + C',local='Local',
              gate='Sum + D',upstream='Sum + A',remove_c='Remove C',remove_d='Remove D',remove_a='Remove A',
              actual='Float',direct='Direct sum',direct_local='Direct local',noise='Noise',sign='Signs',
              reverse='Sum $- C$',scale='Scale',negative='Reflect')
    rows('rect',[[label,*[a['arms'][k][q]for q in ['B','L','R','J','raw']]]for k,label in names.items()])
    names=dict(same='Native',whole='Whole',mixed='C',gate='D',upstream='A',local='C + D',total='C + D + A',
               control='Control C',matched='Size C',negative='Reverse C',delete='Delete C',additive='Additive',
               random='Noise',local_control='Control local',up_control='Control A',no_a='Reverse A',add_only='Add C')
    rows('swap',[[label,*[b['arms'][k][q] for q in ['way','joint','base','strict','raw']]]for k,label in names.items()])
    if 'fresh'not in t:return
    names=dict(same='Native',full='Donor',target_mean='Donor mean',own_mean='Own mean',mean='Overall',
          gate='Gate',up='Up',leading='First',remove='Omit first',tens='Tens',carry='Carry',
          multiplier='Multiplier',pc='PC',ordinal='Order',product='Product')
    for m in ['keep','omit']:
        for n in SIZES:names[m+str(n)]=m.title()+' '+str(n)
    for i in range(len(SEEDS)):
        names['perm'+str(i)]='Permuted '+str(i)
        names['rand'+str(i)]='Random '+str(i)
    data=[]
    for k,label in names.items():
        line=[label]
        for prefix in PROMPTS:
            q=t[prefix]
            a=q['arms'][k]
            sized=q['arms'].get(k+'_size')
            line.extend([f"{q['energy'][k]:.3f}"if k in q['energy']else '--',a['way'],a['joint'],a['kept'],a['raw'],
                         f"{a['margin']:.1f}",sized['joint']if sized else '--'])
        data.append(line)
    rows('pairs',data)

def main(partial):
    original=table('original')
    fit=development(unpack(original['obs']['z']))
    results=dict(ranking=fit['rank'],ranks={k:b.shape[1]for k,b in fit['axes'].items()})
    for label in PROMPTS:
        if partial and not (DATA/(label+'.json.gz')).exists():continue
        raw=original if label=='original'else table(label)
        b=validate(raw,label,fit)
        q=results[label]=pair_score(raw,*b,fit)
        print(label,q['N'],q['n_selected'],q['pairs'],q['both_selected'])
        for k in ('full','leading','remove','gate','up'):print(k,q['arms'][k])
        if label=='original':
            results['interaction']=interaction(raw,*b)
            a=results['interaction']
            print('rect',a['rectangle']['n'],{k:v['J']for k,v in a['rectangle']['arms'].items()})
            print('swap',a['exchange']['n'],{k:v['joint']for k,v in a['exchange']['arms'].items()})
    report(results)
    (ROOT/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main('--partial'in sys.argv)

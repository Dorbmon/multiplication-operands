"""Tests of one scalar in ordinary multiplication and in the restricted calculation."""
import gzip,json
import numpy as np
from plan import DATA,ROOT
from receiver_plan import rows,target
from mix_plan import TRAIN,summary,decode
from depth_report import INDEX,SLOPE,count
from short_plan import SOURCES,NATIVE,ARMS,PATCH,fit_stats

def collect(groups,names,size):
    for g in groups:assert set(g['ids'])==set(g['logits'])==set(names)
    ids={k:np.vstack([g['ids'][k]for g in groups])for k in names}
    logits={k:np.vstack([g['logits'][k]for g in groups])for k in names}
    for k,y in ids.items():
        z=logits[k]
        assert y.shape==(size,4)and np.all(y>=0)and np.isfinite(z).all()and z.shape==(size,10)
        digit=(y[:,1]>=15)&(y[:,1]<25)
        assert np.array_equal(z[digit].argmax(1)+15,y[digit,1])
        assert np.array_equal(y[:,0],ids[names[0]][:,0])
    return ids,logits

def native(part,orientation):
    n,b=np.asarray(part['rows']).T
    p=n*b
    h=p//100
    t=(p%100)//10
    correct=target(p)
    groups=part['groups']
    y,x=collect(groups,NATIVE,len(n))
    assert np.array_equal(y['base'],y['same'])and np.array_equal(x['base'],x['same'])
    a=np.concatenate([g['z']for g in groups])
    assert a.shape==n.shape and np.isfinite(a).all()
    v=orientation*a
    ok=(y['base']==correct).all(1)
    facts=dict(n=count(ok),N=len(ok),left=len(set(n[ok])),scores={},orders={},
           magnitude=float(np.abs(a[ok]).mean()),std=float(np.std(a[ok])),mean=float(a[ok].mean()))
    for k,z in y.items():
        hit=(z==correct).all(1)
        facts['scores'][k]=dict(exact=count(hit&ok),raw=count(hit),tens=count(ok&(z[:,1]==correct[:,1])))
    i,j=np.where((p[:,None]<p[None]) & (h[:,None]==h[None]))
    cond=ok[i]&ok[j]
    high=(n//10)*b
    carry=(n%10)*b//10
    for key,active in dict(raw=n[i]>0,clean=cond,same_n=cond&(n[i]==n[j]),same_b=cond&(b[i]==b[j]),
        same_t=cond&(t[i]==t[j]),other_t=cond&(t[i]!=t[j]),same_high=cond&(high[i]==high[j])&(t[i]!=t[j]),
        same_k=cond&(carry[i]==carry[j])&(t[i]!=t[j]),fixed_both=cond&(high[i]==high[j])&(carry[i]==carry[j]),
        b_down=cond&(b[i]>b[j]),n_down=cond&(n[i]>n[j])).items():
        d=(v[j]-v[i])[active]
        facts['orders'][key]=dict(n=len(d),plus=count(d>0),ties=count(d==0),correct=float(((d>0)+.5*(d==0)).mean()))
    s,l=('up','down') if orientation>0 else ('down','up')
    d=(x[s]-x[l])@SLOPE
    u,w=y[s][:,1],y[l][:,1]
    valid=ok&(u>=15)&(u<25)&(w>=15)&(w<25)
    facts['dose']=dict(pos=count(ok&(d>0)),slope=float(d[ok].mean()),
                      up=count(valid&(u>w)),down=count(valid&(u<w)),same=count(valid&(u==w)),other=count(ok&~valid))
    return facts

def paired(part,reference,orientation):
    n,b,d=np.asarray(part['rows']).T
    base=target(n*b)
    goal=target(n*d)
    groups=part['groups']
    right=[p['result']['right']for p in reference['parts']]
    y,l=collect(groups,['right',*ARMS]+['src_'+k for k in list(SOURCES[1:])+['key','value']]+
                      ['patch_'+k for k in PATCH],len(n))
    assert np.array_equal(y['right'],np.vstack([g['ids']for g in right]))
    assert np.array_equal(l['right'],np.vstack([g['logits']for g in right]))
    for k in ('nil','patch_right'):
        assert np.array_equal(y['right'],y[k]) and np.array_equal(l['right'],l[k])
    for k in ('clean','target'):
        assert all(a[k]==b[k]for a,b in zip(groups,reference['parts']))
    clean=np.vstack([g['clean']for g in groups])
    assert np.array_equal(clean,y['patch_same'])
    correct=np.vstack([g['target']for g in groups])
    ok=(clean==base).all(1)&(correct==goal).all(1)
    hit={k:(z==goal).all(1)for k,z in y.items()}
    hit['unrestricted']=(np.vstack([z['result']['full']['ids']for z in reference['parts']])==goal).all(1)
    out=dict(n=count(ok),N=len(n),left=len(set(n[ok])),scores={},delta={},comparisons={})
    for k,z in hit.items():
        out['scores'][k]=dict(exact=count(z&ok),raw=count(z),gain=count(z&ok&~hit['right']),
                  lost=count(~z&ok&hit['right']),kept=count(z&ok&hit['unrestricted']),
                  common=count(z&ok&hit['XYZ']))
        if k in y:
            out['scores'][k].update(tens=count(ok&(y[k][:,1]==goal[:,1])),base=count(ok&(y[k]==base).all(1)))
    neural={k:np.concatenate([g['scalar'][k]for g in groups])for k in groups[0]['scalar']}
    assert set(neural)==set(SOURCES)|{'old','right','oracle'}
    predicted={k:np.concatenate([g['calc'][k]for g in groups])for k in groups[0]['calc']}
    delta=neural['four']-neural['right']
    order=(d-b)*orientation
    ordinary=neural['oracle']-neural['old']
    for k,w in dict(ordinary=ordinary,edited=delta,right=neural['right']-neural['old'],**predicted).items():
        assert np.isfinite(w).all()and w.shape==n.shape
        out['delta'][k]=dict(correct=count(ok&(w*order>0)),ties=count(ok&(w==0)),
            error=float(np.linalg.norm((w-delta)[ok])/np.linalg.norm(delta[ok])),
            avg=float(abs(w[ok]).mean()),corr=float(np.corrcoef(w[ok],delta[ok])[0,1]))
    left,which=np.unique(n[ok],return_inverse=True)
    sizes=np.bincount(which)
    weights=np.random.default_rng(631102).multinomial(len(left),np.ones(len(left))/len(left),10000)
    for i,j in [('XYZ','right'),('XYZ','X'),('XYZ','XZ'),('XYZ','direct'),('XYZ','XY'),('XYZ','src_mean'),
                ('simple','right'),('serial','right'),('patch_with','right'),('patch_reset','right'),('XYZ','simple')]:
        delta=hit[i].astype(int)-hit[j].astype(int)
        s=np.bincount(which,weights=delta[ok])
        out['comparisons'][i+'-'+j]=dict(gained=count(ok&(delta>0)),lost=count(ok&(delta<0)),
         positive=count(s>0),negative=count(s<0),interval=np.quantile((weights@s)/(weights@sizes),[.025,.975]).tolist())
    return out

def evaluate(table):
    raw,mix=[json.load(gzip.open(DATA/(name+'.json.gz')))for name in ['short','mix']]
    plan=summary(mix['design'])
    assert raw['bs']==mix['bs']==100 and raw['meta']==mix['meta']
    first=raw['first']
    assert first==plan['22']['top'][0] and raw['second']==plan['23']['top'][:16]
    assert raw['train']==list(map(list,TRAIN)) and raw['stats']==fit_stats(raw['dev'])
    v=decode(mix['design']['weights']['22'],10,4864)[:,first]
    assert np.array_equal(raw['read'],v)
    slope=float(v@SLOPE)
    results=dict(first=first,second=raw['second'],stats=raw['stats'],slope=slope,
                 corr=float(np.corrcoef(v,INDEX)[0,1]),weights=v.tolist(),native={},paired={})
    for key in ['original','new','fresh']:
        for mode in ('native','test'):
            part=raw['results'][key+'_'+mode]
            ref=mix['results'][key]
            assert part['rows']==list(map(list,rows(mode))) and part['prefix']==ref['prefix']
            if mode=='native':
                results['native'][key]=native(part,np.sign(slope))
            else:results['paired'][key]=paired(part,ref,np.sign(slope))
    labels={'right':'Right alone','unrestricted':'All responses','X':'$X$','Y':'$Y$','Z':'$Z$','XY':'$X+Y$',
      'XZ':'$X+Z$','YZ':'$Y+Z$','XYZ':'$X+Y+Z$','to_X':'$X+Y+Z(X)$','to_Y':'$X+Y+Z(Y)$',
      'direct':'$X+Z(X)$','serial':'$Y+Z(Y)$','serial_Z':'$Z(Y)$','negative':'Negative',
      'up':'Up 22','gate':'Gate 22','other_up':'Up 23','other_gate':'Gate 23','step':'Up then gate',
      'linearized':'Linear 22','norm':'Residual 22','simple':'Linear then gate',
      'src_mean':'Mean','src_reverse':'Reversed symbols','src_full':'Continuous','src_key':'Key','src_value':'Value',
      'src_no7':'No H7','src_no8':'No H8','src_no20':'No M20','src_only20':'Pair and M20','src_actual_change':'Oracle step',
      'patch_only':'Target alone','patch_with':'Target with right','patch_h7':'Target with H7','patch_h8':'Target with H8',
      'patch_static':'Original','patch_mirror':'Reflected','patch_reset':'Reconstructed'}
    def collect(key):
        for panel in results['paired'].values():
            r=panel['scores'][key]
            yield from [r[k]for k in ('exact','raw','kept','gain','lost')]
    table('short',[[label,*collect(k)]for k,label in labels.items()])
    groups={'base':'Native','zero':'Zero','mean':'Mean','conditional':'Conditional','flip':'Reflect','up':'Raise','down':'Lower'}
    table('cell',[[label,*[q['scores'][k][v]for q in results['native'].values() for v in ['tens','exact','raw']]]
                for k,label in groups.items()])
    subsets={'raw':'All','clean':'Clean','same_t':'Tens equal','other_t':'Tens differ','same_n':'Fixed left','same_b':'Fixed right',
            'same_high':'Fixed high','same_k':'Fixed carry','fixed_both':'Both fixed','n_down':'Left falls','b_down':'Right falls'}
    rec=[]
    for k,name in subsets.items():
        row=[name]
        for q in results['native'].values():
            z=q['orders'][k]
            row+=[z['n'],z['ties'],f"{z['correct']:.3f}"]
        rec.append(row)
    table('cell_order',rec)
    (ROOT/'short.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    return results

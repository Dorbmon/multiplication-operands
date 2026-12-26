"""Verify the single-source response and separate clamps from residual attribution."""
import gzip
import json
import math

import numpy as np
from plan import DATA, ROOT, DEV, grid
from receiver_plan import READ, rows, target
from depth_plan import MODULES, settings

INDEX=np.arange(10)-4.5
SLOPE=INDEX/(INDEX@INDEX)
PROJ=('skip','A22',*MODULES,'final','gain')
TERMS=PROJ[:5]+('addition','gain','readout','total')

def count(z):return int(np.count_nonzero(z))

def split(z,ok):
    a,b=(z[j]['mask7'] for j in ('-1','1'))
    u,v=(q['raw'] for q in (a,b))
    # At this token the inputs to A22 agree. Any difference in the
    # unrestricted result is carried by its output and later writes.
    assert np.array_equal(u['skip'],v['skip'])
    avg=(v['gain']+u['gain'])*.5
    w={name:avg*(v[name]-u[name]) for name in PROJ[:5]}
    w['addition']=avg*(v['final']-u['final'])-sum(w.values())
    w['gain']=(v['gain']-u['gain'])*(u['final']+v['final'])*.5
    reconstructed=v['final']*v['gain']-u['final']*u['gain']
    assert np.allclose(sum(w.values()),reconstructed,atol=1e-10,rtol=0)
    actual=(b['logits']-a['logits'])@SLOPE
    w['readout']=actual-reconstructed
    assert np.allclose(sum(w.values()),actual,atol=1e-10,rtol=0)
    w['total']=actual
    assert tuple(w)==TERMS
    return {name:dict(signed=float(x[ok].mean()),pos=count(ok&(x>0)),
                   absolute=float(abs(x[ok]).mean()),raw=float(x.mean())) for name,x in w.items()}

def exact_rows(part,native):
    size=len(part['rows'])
    plan=settings(native)
    assert part['settings']==plan
    signs=('-1','1') if native else ('1',)
    assert all(set(g)==set(signs)for g in part['parts'])
    data={}
    for sign in signs:
        blocks=[g[sign] for g in part['parts']]
        assert all(set(g)==set(plan)|{'check'}for g in blocks)
        output=data[sign]={}
        for key in plan:
            y=np.vstack([g[key]['ids'] for g in blocks])
            z=np.vstack([g[key]['logits'] for g in blocks])
            assert y.shape==(size,2 if native else 4) and y.min()>=0
            assert z.shape==(size,10) and np.isfinite(z).all()
            digit=(y[:,1]>=15)&(y[:,1]<25)
            assert np.array_equal(y[digit,1],z[digit].argmax(1)+15)
            columns=set(PROJ) if key in ('mask7','original') else set()
            assert all(set(g[key]['raw'])==columns for g in blocks)
            values={k:np.concatenate([g[key]['raw'][k]for g in blocks])for k in columns}
            assert all(v.shape==(size,)and np.isfinite(v).all()for v in values.values())
            output[key]=dict(ids=y,logits=z,raw=values)
        check=np.vstack([g['check'] for g in blocks])
        assert check.shape==(size,4)and check.min()>=0 and np.isfinite(check).all()
        output['check']=check
    return data

def analyze(part,original,bits,native):
    ids={k:np.asarray(v)for k,v in original['ids'].items()}
    assert part['prefix']==original['prefix']==bits['prefix']
    assert part['rows']==original['rows']==bits['rows']
    z=exact_rows(part,native)
    inputs=np.array(part['rows']).T
    n,b=inputs[:2]
    ok=(ids['clean']==target(n*b)).all(1)
    goal=target(n*inputs[-1])
    if not native:ok&=(ids['target']==goal).all(1)
    results=dict(n=count(ok),N=len(ok),inputs=len(set(n[ok])),replay={},scores={},effects={})
    for sign,out in z.items():
        t=out['original']
        expect='clean' if native else 'right'
        assert np.array_equal(t['ids'],ids[expect][:,:t['ids'].shape[1]])
        assert np.array_equal(t['logits'],original['logits']['sham' if native else 'right'])
        for name in part['settings']:
            assert np.array_equal(t['ids'][:,0],out[name]['ids'][:,0])
        ref=np.asarray(ids['p'+str(50*int(sign))][:,:2]if native else bits['ids']['b2'])
        difference=(out['mask7']['ids']!=ref).any(1)
        results['replay'][sign]=dict(disagreements=count(difference),eligible=count(ok&difference))
        if native:
            q=np.array(original['logits']['p'+str(50*int(sign))])
            results['replay'][sign].update(max_logit=float(abs(q-out['mask7']['logits']).max()))
    all_checks=np.vstack([x['check'] for x in z.values()]).sum(0)
    assert all_checks[0]>0 and all_checks[1]/all_checks[0]<1e-10
    results['identity']=dict(norm_squared=all_checks[0],rmse_ratio=float((all_checks[1]/all_checks[0])**.5),
             key_energy=float(all_checks[2]/all_checks[0]),value_energy=float(all_checks[3]/all_checks[0]))
    if native:
        assert np.array_equal(z['-1']['original']['logits'],z['1']['original']['logits'])
        results['decompose']=split(z,ok)
    else:
        hit={k:(z['1'][k]['ids']==goal).all(1) for k in part['settings']}
    quantity={}
    for key in part['settings']:
        upper=z['1'][key]
        if native:
            lower=z['-1'][key]
            u,v=lower['ids'][:,1],upper['ids'][:,1]
            digits=(u>=15)&(u<25)&(v>=15)&(v<25)
            slope=(upper['logits']-lower['logits'])@SLOPE
            quantity[key]=slope
            results['scores'][key]=dict(mean=float(slope[ok].mean()),raw=float(slope.mean()),pos=count(ok&(slope>0)),
                  up=count(ok&digits&(v>u)),down=count(ok&digits&(v<u)),same=count(ok&digits&(v==u)),
                  other=count(ok&~digits))
        else:
            quantity[key]=hit[key].astype(float)
            results['scores'][key]=dict(hit=count(ok&hit[key]),raw=count(hit[key]),
                    tens=count(ok&(upper['ids'][:,1]==goal[:,1])),
                    gain=count(ok&hit[key]&~hit['original']),loss=count(ok&~hit[key]&hit['original']),
                    vs_full_gain=count(ok&hit[key]&~hit['mask7']),vs_full_loss=count(ok&~hit[key]&hit['mask7']))
    # Average the marginal change over every ordering of the three downstream responses.
    total=np.zeros(len(ok))
    for j,name in enumerate(MODULES):
        weight=1<<j
        changes=[]
        effect=np.zeros(len(ok))
        for mask in range(8):
            if mask&weight:continue
            step=quantity[f'mask{mask|weight}']-quantity[f'mask{mask}']
            changes.append(float(step[ok].mean()))
            effect+=step/(3*math.comb(2,mask.bit_count()))
        total+=effect
        results['effects'][name]=dict(mean=float(effect[ok].mean()),min=min(changes),max=max(changes))
    assert np.allclose(total,quantity['mask7']-quantity['mask0'])
    left,which=np.unique(n[ok],return_inverse=True)
    sizes=np.bincount(which)
    weights=np.random.default_rng(568018).multinomial(len(sizes),np.ones(len(sizes))/len(sizes),10000)
    results['comparisons']={}
    for i,j in [('mask7','mask0'),('mask7','original'),('mask7','value'),('mask7','constant'),
                ('constant','original'),('constant','flip'),('value','key')]+[('mask7','mask'+str(i))for i in (6,5,3)]:
        d=(quantity[i]-quantity[j])[ok]
        s=np.bincount(which,weights=d)
        results['comparisons'][i+'-'+j]=dict(mean=float(d.mean()),positive=count(s>0),negative=count(s<0),
                  interval=np.quantile((weights@s)/(weights@sizes),[.025,.975]).tolist())
    return results

def evaluate(table):
    raw,orig,bits=[json.load(gzip.open(DATA/(x+'.json.gz'))) for x in ('depth','receiver','alphabet')]
    assert raw['meta']==orig['meta']==bits['meta'] and raw['bs']==100 and raw['order']==list(MODULES)
    prob=np.array(raw['prob'])
    h=np.asarray(raw['first'])
    assert prob.shape==(215,len(READ)) and np.all((prob>=0)&(prob<=1))
    assert h.shape==(215,)and h.min()>=0 and h.max()<=9
    weights=np.stack([prob[h==j].mean(0) if j in h else prob.mean(0) for j in range(10)])
    assert np.allclose(weights,raw['weights'],rtol=1e-6)
    score={}
    for tag in ('original','new'):
        for panel in ('native','test'):
            k=tag+'_'+panel
            assert raw['groups'][k]['rows']==list(map(list,rows(panel)))
            score[k]=analyze(raw['groups'][k],orig['groups'][k],bits['groups'][k],panel=='native')
    names={f'mask{j}':r'\texttt{'+format(j,'03b')[::-1]+'}'for j in range(8)}
    names.update(original='Reference',key='Key',value='Value',averaged='Mean weight',constant='Fixed step',
           constant_key='Step and key',flip='Reverse',constant_direct='Step direct',value_direct='Value direct')
    p=[]
    for key,label in names.items():
        row=[label]
        for tag in ('original','new'):
            q=score[tag+'_native']['scores'][key]
            y=score[tag+'_test']['scores'].get(key,{})
            row+= [f"{q['mean']:.3f}",*[q[k]for k in ('pos','up','down')],*[y.get(k,'--')for k in ('tens','hit','raw','gain','loss')]]
        p.append(row)
    table('clamps',p)
    labels={'skip':'Input','A22':'A22','M22':'M22','A23':'A23','M23':'M23','addition':'Additions',
            'gain':'Norm','readout':'Readout','total':'Total'}
    rows_out=[]
    for k,label in labels.items():
        row=[label]
        for tag in ('original','new'):
            q=score[tag+'_native']['decompose'][k]
            row+=[f"{q[t]:.4f}" for t in ('signed','absolute','raw')]+[q['pos']]
        rows_out.append(row)
    table('terms',rows_out)
    (ROOT/'depth.json').write_text(json.dumps(score,indent=2,allow_nan=False)+'\n')
    return score

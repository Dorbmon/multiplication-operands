"""Trace the multiplier value from the vocabulary embedding to a product."""
import numpy as np
import early_plan
from gain_plan import correct,choose
from gain_report import delta

def analyze(load,table):
    o=load('early')
    assert o['facts']==[[n,d]for n in range(10,100)if n//10 in (2,5,8)and n!=23 for d in range(1,10)]
    m=early_plan.select(o['errors'])
    assert m==o['choice'] and o['batch']==256
    assert set(o['constants'])=={k+str(i)for k in ['a','m']for i in range(16)}
    assert all(len(v)==896 and np.isfinite(v).all()for v in o['constants'].values())
    vals={k:np.asarray(v)for k,v in o['tables'].items()}
    assert all(t.shape==(9,64)for t in vals.values())
    assert all(np.isfinite(t).all()for t in vals.values())
    assert np.array_equal(vals['selected'],vals['best'+str(len(m['selected']))])
    assert o['gain']==choose(load('gain')['dev'])
    w=vals['native']
    scale=np.sum((w-w.mean(0))**2)
    errors={k:float(np.sum((x-w)**2)/scale)for k,x in vals.items()}
    for k,i in m['best'].items():
        assert abs(errors['best'+k]-o['errors'][i])<1e-5
    assert abs(errors['complement']-o['errors'][65535-m['chosen']])<1e-5
    out=dict(choice=m,errors=errors,number=int(np.sum(np.asarray(o['errors'])<=.1)),
             fewest=len(m['selected']),fit=bool(errors['selected']<=.10),counts={})
    e=np.asarray(o['errors'])
    fits=np.flatnonzero(e<=.1)
    out['by_size']=[sum(i.bit_count()==k for i in fits) for k in range(17)]
    out['by_layer']={str(i):dict(within=int(((fits>>i)&1).sum()),
                without=float(e[((np.arange(len(e))>>i)&1)==0].min()),
                flipped=float(e[m['chosen']^(1<<i)]))for i in range(16)}
    n,b,d=np.array(o['pairs']).T
    restricted=['restricted_'+k for k in ['original','gain','gain_without20','mean','boost']]
    for label in ['original','new']:
        r=o[label]
        ref=load('bounded_'+label)
        assert o['pairs']==ref['pairs'] and r['prefix']==ref['prefix']
        y=r['ids']
        keep={k for k in vals if not k.startswith('best') or label=='original' or k in ('best0','best16')}
        assert set(y)==keep|set(restricted)|{'clean','target'}
        assert all(np.shape(z)==(len(n),5)for z in y.values())
        for k,h in [('clean','clean'),('target','target'),('development','unrestricted')]:
            assert y[k]==ref['ids'][h]
        ok=correct(y['clean'],n*b)&correct(y['target'],n*d)
        hits={k:correct(z,n*d)for k,z in y.items()}
        scores=out['counts'][label]=dict(n=int(ok.sum()),total=len(n),arms={},paired={})
        for k,h in hits.items():
            scores['arms'][k]=dict(correct=int((ok&h).sum()),raw=int(h.sum()),
                      retained=int((ok&h&hits['development']).sum()))
        for k in ['selected','complement','live_keep','live_drop','best0']:
            scores['paired'][k]=delta(hits[k],hits['development'],n,ok)
    def counts(key,fields=['correct','retained','raw']):
        return [out['counts'][label]['arms'][key][f]for label in ['original','new']for f in fields]
    row_names={'development':'Ordinary table','native':'Reference for fit','raw':'Raw embedding','best0':'No MLP',
        'best16':'All MLPs','selected':'Selected','complement':'Complement','no_skip':'Omit skip',
        'live_keep':'Live, selected','live_drop':'Live, complement','live_zero':'Live, no MLP',
        'wrong':'Other digit','restricted_original':'Restricted','restricted_mean':'Restricted H7',
        'restricted_gain':'Restricted gain','restricted_boost':'Centered gain',
        'restricted_gain_without20':'Gain, omit M20'}
    table('early',[[name,'--'if k not in errors else f'{errors[k]:.3f}',*counts(k)]for k,name in row_names.items()])
    table('early_subsets',[[k,f"{errors['best'+k]:.4f}",out['counts']['original']['arms']['best'+k]['correct'],
                out['counts']['original']['arms']['best'+k]['raw']]for k in m['best']])
    return out

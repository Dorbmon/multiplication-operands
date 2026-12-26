"""Verify the full width aligned control and test separate predictions on each pair."""
import gzip
import json
from pathlib import Path
import numpy as np
from panel import panel,guesses

ROOT=Path(__file__).resolve().parent
def read(name):return json.load(gzip.open(ROOT/'data'/(name+'.json.gz')))
def exact(ids):
    result=[]
    for y in ids:
        number=-1
        if 198 in y:
            e=y.index(198)
            if e>0 and y[0]!=15 and all(15<=k<=24 for k in y[:e]):
                number=int(''.join(str(k-15) for k in y[:e]))
        result.append(number)
    return np.array(result)
def total(x):return int(np.count_nonzero(x))

def measure(name,o):
    assert o['cases']==json.loads(json.dumps(panel(name)))
    assert o['ids']['clean']==o['ids']['identity']
    cs=o['cases']
    n,b,p=np.array([s[:3] for s in cs]).T
    u=n%10
    a=n//10
    predictions=[guesses(x,y,c,d) for x,y,z,*dd in cs for c,d in dd]
    assert all(len(set(q.values()))==8 for q in predictions)
    t={k:np.array([q[k] for q in predictions]).reshape(-1,2) for k in predictions[0]}
    assert np.all(t['P']==(10*p+u*b)[:,None])
    assert np.all(t['P']//10%10!=t['base']//10%10)
    assert np.all(t['P']//100!=t['base']//100)
    assert np.all((u*b>=10)&(u*b%10!=0))
    assert np.all(t['M'][:,0]!=t['M'][:,1])
    assert len(set(zip(n.tolist(),b.tolist(),p.tolist())))==len(n)
    clean={k:exact(v).reshape(-1,2) for k,v in o['ids'].items()}
    calib={k:exact(v).reshape(-1,2) for k,v in o['calibration'].items()}
    eligible=((clean['clean']==t['base'])&(calib['clean']==(10*a*b)[:,None])).all(1)
    control={}
    for mode,bank in o['bank'].items():
        valid=exact(bank['clean'])==np.prod(bank['rows'],axis=1)
        def index(c,d):return (c-1)*9+d-1
        control[mode]=np.array([valid[index(x//10,y)] and all(valid[index(c,d)] for c,d in dd) for x,y,_,*dd in cs])
    eligible&=control['0']
    common=eligible&control['iso']&control['1']
    all_rows={}
    for k,y in clean.items():
        hits={label:np.all(y==z,axis=1) for label,z in t.items()}
        r=all_rows[k]={label:total(eligible&z) for label,z in hits.items()}
        r['raw_P']=total(hits['P'])
        r['raw_M']=total(hits['M'])
        r['common_P']=total(common&hits['P'])
        r['common_M']=total(common&hits['M'])
        r['invalid']=total((y<0)&eligible[:,None])
        r['single']=total((y==t['P'])&eligible[:,None])
        r['same']=total(eligible&(y[:,0]==y[:,1]))
        if k in calib:
            applied=np.all(calib[k]==t['anchor'],1)
            r['iso']=total(applied&eligible)
            r['joint']=total(applied&eligible&hits['P'])
    result=dict(total=len(cs),eligible=total(eligible),common=total(common),
              facts=len(set(zip(n[eligible],b[eligible]))),left=len(set(n[eligible])),products=len(set(p[eligible])),rows=all_rows)
    if name=='dev':choice=max(range(15,24),key=lambda l:all_rows[f'0_{l}_ET']['P'])
    else:choice=o['selected']
    result['choice']=choice
    p_arm=clean[f'0_{choice}_ET']
    hit=(p_arm==t['P']).all(1)
    result['by_product']={str(z):dict(n=total(eligible&(p==z)),P=total(eligible&hit&(p==z))) for z in sorted(set(p))}
    result['examples']=[cs[i] for i in np.flatnonzero(eligible&hit)[:5]]
    result['cases_hit']=np.flatnonzero(eligible&hit).tolist()
    return result

def analyze():
    r={name:measure(name,read(name)) for name in ['dev','test','seen']}
    assert len({a['choice'] for a in r.values()})==1
    site=r['dev']['choice']
    for name,obj in r.items():
        print(name,'choice',site,'eligible',obj['eligible'],'common',obj['common'],'facts',obj['facts'])
        for k,x in obj['rows'].items():
            if str(site) in k or k in ['early','early_zero','T','RET'] or k.startswith('0_') and k.endswith('_ET'):
                print(k,x['P'],x['M'],x.get('iso'),x.get('joint'),x['same'])
    records=[]
    for label,k in [('Isolated, $R,E$, B15','early'),('Padded, $R,E$, B15','early_zero'),
                     (r'\midrule $E$ only',f'0_{site}_E'),('Next only','T'),
                     ('Both',f'0_{site}_ET'),('Both with ones',f'1_{site}_ET'),
                     ('Both, isolated',f'iso_{site}_ET')]:
        rec=[label]
        for name in ['test','seen']:
            rec.extend([r[name]['rows'][k][m] for m in ['M','P']])
        records.append(rec)
    def table(file,rows):
        (ROOT.parent/'tables'/(file+'.tex')).write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in rows))
    table('anchors',records)
    table('alignscan',[[l]+[r['dev']['rows'][f'0_{l}_ET'][q] for q in ['M','P','iso','joint']] for l in range(15,24)])
    (ROOT/'results.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':analyze()

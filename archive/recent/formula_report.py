"""Validate the analytic response and score full-generation interventions."""
import numpy as np
from formula_plan import ARMS,calibration
from fixed_plan import SITES,grid
from tap_report import arrays,tally,compare,foil
from scoring import load
NAMES={'base':'Unchanged','target':'New input','sham':'Identity','full':'Both effects','now':'Immediate only',
       'future':'Later only','computed':'Predicted shift','coefficient':'Mean factor','fixed_V':'Fixed values',
       'table':'Both fixed','negative':'Negate table','wrong':'Other digit','blocks01':'First two',
       'after01':'After first two','block0':'Only B0','block1':'Only B1','no0':'Except B0','no1':'Except B1',
       'table01':'Table, first two','table_late':'Table, later','stop':'Restore units','through':'Supply units'}

def measure(key,r):
    o=load(key+'_formula')
    assert o['meta']==r['meta'] and o['rows']==grid() and o['sites']==SITES[key]
    assert o['calibration']==calibration()
    assert o['sites']==([15,19] if key=='q35s' else [19,23]) and o['meta']['dtype']=='bfloat16'
    sites={str(i) for i,t in enumerate(o['meta']['layers'][:o['sites'][0]]) if t=='linear_attention'}
    assert set(o['checks'])==set(o['stats'])==sites
    ids,orig,hits,n=arrays(o)
    assert set(ids)==set(ARMS) and np.array_equal(ids['base'],ids['sham'])
    b=np.array(o['rows'])[:,1]
    other=[10*foil(foil(x//10))+x%10 for x in n]
    assert all(z!=y and z//10!=foil(y//10)for z,y in zip(n,other))
    q=o['meta']
    labels=[[q['digits'][int(i)]for i in str(x*y)]+q['nl']for x,y in zip(other,b)]
    ok=orig['base']&hits['target']
    out=dict(n=tally(ok),arms={},paired={},layers={})
    for k,y in ids.items():
        other_hits=np.array([z[:len(w)].tolist()==w for z,w in zip(y,labels)])
        assert not np.any((hits[k]|orig[k])&other_hits)
        out['arms'][k]=dict(hit=tally(ok&hits[k]),base=tally(ok&orig[k]),wrong=tally(ok&other_hits),
                        raw=tally(hits[k]),both=tally(ok&hits[k]&hits['full']))
    for a,c in [('now','future'),('computed','now'),('table','computed'),('table','through'),('through','stop')]:
        out['paired'][a+'-'+c]=compare(hits[a],hits[c],ok,n)
    overall=np.zeros(5)
    for j,x in o['checks'].items():
        conv=np.array(x['conv'])
        c=np.asarray(x['coefficient'])
        assert conv.shape==(2,)and np.isfinite(conv).all()and conv[1]>0
        assert c.ndim==2 and len(c)==30 and np.isfinite(c).all()
        assert np.max(np.abs(c))<=1
        z=np.asarray(o['stats'][j])
        assert z.shape==(len(n),5) and np.isfinite(z).all() and z.min()>=0
        totals=z.sum(0)
        assert totals[0]>0
        overall+=totals
        out['layers'][j]=dict(width=c.shape[1],conv=float(conv[0]/conv[1]),
             scale=totals[0],relative=(totals[1:]/totals[0]).tolist(),mean=c.mean(0).tolist(),std=c.std(0).tolist())
    out['relative']=(overall[1:]/overall[0]).tolist()
    return out

def save(data,table):
    r=data['q35s'].get('formula')
    if not r:return
    rows=[[NAMES[k],*[v[h]for h in ('hit','base','wrong','raw')]] for k,v in r['arms'].items()if k!='sham']
    table('series_formula',rows)
    def fmt(q):return f'{q:.4g}'
    rows=[[j,fmt(v['conv']),fmt(v['scale']),*map(fmt,v['relative'])]for j,v in r['layers'].items()]
    table('series_formula_terms',rows)
    avail=[(k,data[k]['formula'])for k in ['q35m','q35b'] if 'formula'in data.get(k,{})]
    if not avail:return
    rows=[[NAMES[k],*[z['arms'][k][h] for _,z in avail for h in ('hit','base','wrong','raw')]]for k in r['arms'] if k!='sham']
    table('series_formula_large',rows)
    rows=[]
    for k in ['q35s','q35m','q35b']:
        if 'formula' not in data.get(k,{}):continue
        z=data[k]['formula']
        rows.append([{'q35s':'0.8B','q35m':'4B','q35b':'9B-Base'}[k],z['n'],*map(fmt,z['relative']),
                    *[z['arms'][h]['both'] for h in ('now','future','computed','table')]])
    table('series_formula_retention',rows)

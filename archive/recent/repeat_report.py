"""Validate and score two-site free decoding."""
import numpy as np
from panel import ALT_PREFIX,rectangles,extra_rectangles
from scoring import load

def score_ids(o):
    n,b,m,d=np.asarray(o['cases']).T
    meta=o['meta']
    def ids(rows):
        return np.array([[meta['digits'][int(v)] for v in str(x)]+meta['nl'] for x in rows])
    labels={k:ids(col) for k,col in zip('BXYJ',[n*b,m*b,n*d,m*d])}
    assert np.all(np.diff(np.sort(list(labels.values()),axis=0),axis=0)[:,:,:3]!=0)
    raw={k:np.array(v) for k,v in o['ids'].items()}
    assert all(v.shape==(len(n),4) for v in raw.values())
    assert np.array_equal(raw['sham'],raw['B'])
    hits={k:{t:(x==v).all(1) for t,x in labels.items()} for k,v in raw.items()}
    ok=np.logical_and.reduce([hits[k][k] for k in 'BXYJ'])
    result=dict(n=int(ok.sum()),total=len(n),left=len(np.unique(n[ok])),
           clean={k:int(hits[k][k].sum()) for k in 'BXYJ'},arms={})
    for k,comp in hits.items():
        sub=result['arms'][k]={label:int((v&ok).sum()) for label,v in comp.items()}
        sub['raw']=int(comp['J'].sum())
        sub['first']=int((ok&(raw[k][:,0]==labels['J'][:,0])).sum())
        for ref in ('first','full'):
            if ref not in hits:continue
            sub[ref+'_gain']=int((ok&comp['J']&~hits[ref]['J']).sum())
            sub[ref+'_loss']=int((ok&~comp['J']&hits[ref]['J']).sum())
    if 'L' in hits and 'Y2' in hits:
        for label,left,right in [('first','L1','Y1'),('full','L','Y2')]:
            if label in hits and left in hits and right in hits:
                result['arms'][label]['triple']=int((ok&hits[left]['X']&hits[right]['Y']&hits[label]['J']).sum())
    return result

def measure(key,row,phase,kind='repeat'):
    o=load(key+'_'+kind+'_'+phase)
    assert o['phase']==phase and o['sites']==[19,23]
    assert o['sites']==[row['selection']['full'],row['mlp']]
    assert o['meta']=={**row['meta'],'prefix':ALT_PREFIX if phase=='extra' else row['meta']['prefix']}
    assert o['cases']==(rectangles() if phase=='original' else extra_rectangles())
    if kind=='repeat':
        assert o['plan']==dict(sham=['',''],first=['TUR',''],last=['','TUR'],
                  T=['TUR','T'],U=['TUR','U'],R=['TUR','R'],TU=['TUR','TU'],UR=['TUR','UR'],
                  TR=['TUR','TR'],full=['TUR','TUR'],L=['TU','TU'],Y2=['R','R'],L1=['TU',''],Y1=['R',''],
                  E=['TUR','TUR'],later=['TUR','TUR'],E_ref=['TUR',''],later_ref=['TUR',''])
        assert o['references']==[['E_ref','E'],['later_ref','later']]
    return score_ids(o)

def save_table(rows,table,labels):
    output=[]
    events=[]
    for k,r in rows.items():
        for phase,x in r.get('repeat',{}).items():
            a=x['arms']
            output.append([labels[k],x['total'],x['n'],*[a[h]['J'] for h in ['first','last','T','U','R','TU','UR','TR','full','E','later']]])
            events.append([labels[k],x['n'],a['L1']['X'],a['L']['X'],a['Y1']['Y'],a['Y2']['Y'],a['first']['triple'],a['full']['triple'],a['first']['raw'],a['full']['raw'],a['full']['first_gain'],a['full']['first_loss']])
    table('series_repeat',output)
    table('series_repeat_events',events)

"""Score frozen upstream response transport on unused commuted equations."""
import base64
import gzip
import json
import numpy as np
from adjacent_plan import rows, arms, channel_masks, NAMES, ORDER, PREFIX, SITE, HEADS
from panel_shift import DATA,DIGIT

def count(t):return int(np.count_nonzero(t))

def inspect_bank(data):
    assert data['index']==[list(v)for v in ORDER] and data['labels']==NAMES+['prior']
    assert tuple(data['shape'][:3])==(len(ORDER),len(data['labels']),2)
    r=np.frombuffer(base64.b64decode(data['packed'],validate=True),dtype='<u2')
    v=(r.astype(np.uint32)<<16).view('<f4').reshape(data['shape']).astype(float)
    assert np.isfinite(v).all()
    # The changed input at the lag must not affect the digit itself.
    assert np.array_equal(v[:,2:len(NAMES)-1,0],np.broadcast_to(v[:,0:1,0],v[:,2:len(NAMES)-1,0].shape))
    assert np.array_equal(v[:,1,0],v[:,NAMES.index('plus'),0])
    den=np.square(v[:,1]-v[:,0]).sum(axis=(0,2))
    assert min(den)>0
    return {k:(np.square(v[:,i]-v[:,1]).sum(axis=(0,2))/den).tolist()for i,k in enumerate(data['labels'])}

def measure(table):
    with gzip.open(DATA/'adjacent.json.gz')as f:o=json.load(f)
    assert o['plans']==arms() and o['rows']==rows() and o['site']==SITE
    assert o['channels']==channel_masks()[0] and o['prefix']==PREFIX
    assert (o['meta']['name'],o['meta']['revision'])==DIGIT['q35s'][:2]
    assert o['meta']['nl']==[198] and o['meta']['digits']==list(range(15,25))
    v=inspect_bank(o['bank'])
    n,b,d=np.array(o['rows']).T
    assert len(n)==154 and len(set(n))==77 and (n*b//100!=n*d//100).all()
    def labels(q):
        return np.array([[15+int(t) for t in str(u)]+[198]for u in q])
    start=labels(n*b)
    end=labels(n*d)
    ids={k:np.array(y)for k,y in o['ids'].items()}
    assert set(ids)==set(o['plans']) and all(y.shape==end.shape for y in ids.values())
    assert np.array_equal(ids['identity'],ids['clean'])
    keep={k:(y==start).all(1)for k,y in ids.items()}
    hit={k:(y==end).all(1)for k,y in ids.items()}
    ok=keep['clean']&hit['target']
    err=np.asarray(o['checks'])
    assert err.shape==(len(n),3,2)and np.isfinite(err).all()and err.min()>=0
    bank=(err.sum(0)[:2]/err.sum(0)[2]).tolist()
    out=dict(n=count(ok),total=len(n),operands=len(set(n[ok])),error=v,live=bank,
             prefix_changed=count((ids['same']!=ids['clean']).any(1)),counts={},differences={})
    for k,y in ids.items():
        correct=y==end
        out['counts'][k]=dict(first=count(ok&correct[:,0]),target=count(ok&hit[k]),base=count(ok&keep[k]),
                           raw=count(hit[k]),same=count(ok&(y==ids['SO']).all(1)),
                           retained=count(ok&hit[k]&hit['SO']))
    for u,w in [('SO','S'),('SO','O'),('SO','prefix'),('SO','lag'),('SO','prior'),
                ('lag','keep512'),('lag','drop512'),('prior','prior_S'),('prior','prior_O'),
                ('prior','opposite'),('prior','average')]:
        delta=hit[u].astype(int)-hit[w].astype(int)
        names,g=np.unique(n[ok],return_inverse=True)
        results=np.bincount(g,weights=delta[ok])
        m=np.random.default_rng(31145).multinomial(len(names),np.ones(len(names))/len(names),10000)
        out['differences'][u+'-'+w]=dict(gain=count(ok&(delta>0)),loss=count(ok&(delta<0)),
                   positive=count(results>0),negative=count(results<0),
                   interval=np.quantile((m@results)/(m@np.bincount(g)),[.025,.975]).tolist())
    def columns(k):
        return [out['counts'][k][q] for q in ('first','target','base','raw','retained')]
    def rows_table():
        names={'S':'S','O':'O','SO':'Both','pair':'H0,H3','same':'Same','prefix':'Prefix','plus':'Plus',
             'operator':'O lag','lag':'Lag','early':'First two','late':'Later','keep512':'Selected','drop512':'Rest',
             'random512':'Random','predicted':'Shift','negative':'Reverse','prior_S':'Old S','prior_O':'Shift O',
             'prior':'Both old','opposite':'Opposite','average':'Mean'}
        for k,name in names.items():
            error='--'
            if k in NAMES[2:]:error=f'{v[k][1]:.3f}'
            elif k=='average':error=f"{v['prior'][1]:.3f}"
            yield [name,*columns(k),error]
    table('adjacent',list(rows_table()))
    table('adjacent_heads',[[h,*[out['counts'][label+str(h)][q]for label in ('S','O','SO','omit')for q in ('first','target')]]for h in HEADS])
    return out

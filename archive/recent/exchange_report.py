"""Paired predictions when exchanging a mixed term from three ordinary inputs."""
import numpy as np
from matched import panel,ARMS,facts,digits
from scoring import load
from product_plan import LAYERS

def score(key,row,layer,transfer=False):
    o=load(key+'_transfer' if transfer else f'{key}_swap_{layer}')
    if transfer:
        original=load(f"{key}_swap_{o['source']}")
        assert o['natural']==original['natural']
        for name in ('same','change'):
            assert o['ids'][name]==original['ids'][name]
            assert o['digit_logits'][name]==original['digit_logits'][name]
    assert o['meta']==row['meta'] and o['receiver']==layer
    rows=panel()
    assert rows==o['cases']
    vocab=sorted(set(f for r in rows for a in r for f in facts(a)))
    assert vocab==list(map(tuple,o['facts']))
    ix={a:i for i,a in enumerate(vocab)}
    truth=np.array([[digits(z) for z in r] for r in rows])
    classes,group=np.unique(np.column_stack([truth[:,0],truth[:,1,3]]),axis=0,return_inverse=True)
    assert (len(classes),len(rows),len(vocab))==(87,431,293)
    ids=np.array(o['natural'])
    tkn=np.array(o['meta']['digits'])
    true=tkn[truth]
    predicted=ids[np.array([[[ix[a] for a in facts(z)] for z in r] for r in rows])]
    base=true[:,:2,3]
    target=base[:,::-1]
    assert (base!=target).all()
    assert np.array_equal(np.array(o['ids']['same']).reshape(-1,2),predicted[:,:2,3])
    ok=(predicted[:,:2,3]==base).all(1)
    strict=(predicted[:,:2]==true[:,:2]).all((1,2))
    assert np.all(~strict|ok)
    counts=np.bincount(group[ok],minlength=len(classes))
    out=dict(n=int(ok.sum()),total=len(rows),strict=int(strict.sum()),groups=int((counts>0).sum()),arms={})
    expected=('same change hold only direct indirect remove digit other drop_digit hidden_input digit_input'.split() if transfer else ARMS)
    assert list(o['ids'])==expected
    ti=truth[:,:2,3].reshape(-1)
    other=truth[:,1::-1,3].reshape(-1)
    j=np.arange(len(ti))
    def margin(k):
        values=np.asarray(o['digit_logits'][k])
        assert values.shape==(len(j),10) and np.isfinite(values).all()
        return (values[j,other]-values[j,ti]).reshape(-1,2)
    initial=margin('same')
    for k in expected:
        y=np.array(o['ids'][k]).reshape(-1,2)
        hit=y==target
        both=hit.all(1)
        delta=(margin(k)-initial)[ok]
        wins=np.bincount(group[ok],weights=both[ok],minlength=len(counts))
        out['arms'][k]=dict(directional=int(hit[ok].sum()),both=int(both[ok].sum()),raw=int(both.sum()),
            strict=int(both[strict].sum()),preserve=int((y[ok]==base[ok]).sum()),
            macro=float(np.mean(wins[counts>0]/counts[counts>0])),gain=float(delta.mean()),
            positive=int((delta>0).all(1).sum()))
    return out

def attach(key,r,partial,exists):
    if key in ('q25','q35s') and (not partial or exists('transfer')):
        start,end=(20,21) if key=='q25' else (17,19)
        assert load(key+'_transfer')['source']==start
        r['transport']=dict(start=start,end=end,**score(key,r,end,True))
    for layer in LAYERS.get(key,[]):
        if not partial or exists('swap_'+str(layer)):
            r.setdefault('exchange',{})[str(layer)]=score(key,r,layer)

def save(rows,table,labels):
    movement=[]
    for key,r in rows.items():
        if 'transport' not in r:continue
        q=r['transport']
        movement.append([labels[key],q['start'],q['end'],q['n'],
                      *[q['arms'][k]['both'] for k in 'change hold only direct indirect remove digit other drop_digit hidden_input digit_input'.split()]])
    table('product_transport',movement)
    main=[]
    ctrl=[]
    extra=[]
    for key,r in rows.items():
        for layer,q in r.get('exchange',{}).items():
            a=q['arms']
            def counts(names,m='both'):return [a[t][m] for t in names.split()]
            main.append([labels[key],layer,q['n'],a['change']['directional'],*counts('change whole delete control matched additive negative')])
            ctrl.append([labels[key],layer,q['strict'],a['change']['strict'],*counts('change keep_size digit other random add_only')])
            extra.append([labels[key],layer,q['groups'],f"{100*a['change']['macro']:.1f}",a['change']['raw'],a['change']['positive'],
                     *[f"{v:.2f}" for v in counts('change control matched additive','gain')]])
    table('product_swap',main)
    table('product_swap_ctrl',ctrl)
    table('product_swap_extra',extra)

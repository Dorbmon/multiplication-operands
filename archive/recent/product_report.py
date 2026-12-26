"""Scoring natural and two-site MLP interventions without loading model weights."""
import numpy as np
from scoring import load
from panel import rectangles
from panel import extra_rectangles,ALT_PREFIX
from product_plan import LAYERS,ARMS

def score(key,row,mode,receiver,phase):
    o=load(f'{key}_product_{mode}_{receiver}_{phase}')
    prefix=ALT_PREFIX if (mode,phase)==('repeat','extra') else row['meta']['prefix']
    assert o['meta']=={**row['meta'],'prefix':prefix}
    assert (o['mode'],o['receiver'],o['phase'])==(mode,receiver,phase)
    assert o['site']==row['selection']['full']
    assert o['cases']==(rectangles() if phase=='original' else extra_rectangles())
    n,b,m,d=np.array(o['cases']).T
    def label(a):return np.array([[o['meta']['digits'][int(v)] for v in str(y)]+o['meta']['nl'] for y in a])
    ids={k:np.asarray(v) for k,v in o['ids'].items()}
    assert set(ids)==set(ARMS)|{'base','X','Y','goal','B','L','R','J'}
    assert all(v.shape==(len(n),4) for v in ids.values())
    assert np.array_equal(ids['J'],ids['same'])
    if mode=='natural':
        assert np.array_equal(ids['J'],ids['goal'])
        for k,v in [('base','B'),('X','L'),('Y','R')]:assert np.array_equal(ids[k][:,0],ids[v][:,0])
    ok=np.logical_and.reduce([(ids[k]==label(a)).all(1) for k,a in zip(('base','X','Y','goal'),[n*b,m*b,n*d,m*d])])
    tg=label(m*d)
    hits={k:(ids[k]==tg).all(1) for k in ARMS}
    target,inverse=np.unique(np.stack([m,d],1)[ok],axis=0,return_inverse=True)
    measure=dict(n=int(ok.sum()),total=len(n),facts=len(target),m=int(len(np.unique(m[ok]))),arms={},mask=np.flatnonzero(ok).tolist())
    for k,flag in hits.items():
        sel=flag&ok
        m1=(ids[k][:,0]==tg[:,0])&ok
        if mode=='natural':assert (sel<=hits['same']).all()
        z=measure['arms'][k]=dict(correct=int(sel.sum()),raw=int(flag.sum()),first=int(m1.sum()),
                    macro=float(np.mean(np.bincount(inverse,weights=flag[ok])/np.bincount(inverse))))
        for name in ['same','sum']:
            z[name+'_loss']=int((ok&~flag&hits[name]).sum())
            z[name+'_gain']=int((ok&flag&~hits[name]).sum())
    stats={k:np.asarray(v)[ok] for k,v in o['stats'].items()}
    assert all(x.shape==(int(ok.sum()),4) and np.isfinite(x).all() for x in stats.values())
    assert np.all(stats['projection']<=stats['mixed']+1.e-5)
    measure['fraction']=(stats['align'].sum(0)/(stats['delta']**2).sum(0)).tolist()
    measure['space']=((stats['projection']**2).sum(0)/(stats['mixed']**2).sum(0)).tolist()
    return measure

def attach(key,row,partial,exists):
    for mode in ['natural','repeat']:
        if mode=='repeat' and key not in ['q35m','q35b']:continue
        for layer in LAYERS.get(key,[]):
            if not partial or exists(f'greedy_{mode}_{layer}'):
                row.setdefault('greedy',{}).setdefault(mode,{})[str(layer)]=free_score(key,row,mode,layer)
            for phase in ['original','extra']:
                if partial and not exists(f'product_{mode}_{layer}_{phase}'):continue
                row.setdefault('applied',{}).setdefault(mode,{}).setdefault(str(layer),{})[phase]=score(key,row,mode,layer,phase)

def save(rows,table,labels):
    greedy=[]
    for k,r in rows.items():
        for mode,d in r.get('greedy',{}).items():
            for layer,x in d.items():
                a=x['arms']
                greedy.append([labels[k],layer,mode,x['n'],*[a[t]['correct'] for t in ['J','sum','mixed','no_c','matched']],
                    a['mixed']['gain'],a['mixed']['loss'],sum(200-q['same'] for q in a.values())])
    table('product_free',greedy)
    natural=[]
    controls=[]
    space=[]
    simple=[]
    applied=[]
    joint_controls=[]
    for k,w in rows.items():
        for mode,results in w.get('applied',{}).items():
            for layer,d in results.items():
                for phase,q in d.items():
                    a=q['arms']
                    def counts(arms,metric='correct'):return [a[t][metric] for t in arms.split()]
                    label=labels[k]
                    if mode=='repeat':
                        applied.append([label,q['total'],q['n'],*counts('same sum mixed no_c matched noise sign input no_local')])
                        joint_controls.append([label,q['total'],q['n'],*counts(
                            'sum_noise sum_sign sum_matched mixed_matched sum_digit sum_other sum_rand_sub no_digit no_other rand_sub'),
                            f"{100*q['space'][0]:.1f}"])
                        continue
                    cols=[label,layer,q['total'],q['n']]
                    natural.append(cols+counts('sum mixed input no_c no_local no_gate no_norm first_only later_only'))
                    controls.append(cols+counts('no_c matched noise sign reverse sum_noise sum_sign sum_matched mixed_matched'))
                    space.append(cols+counts('no_digit no_other rand_sub sum_digit sum_other sum_rand_sub')+
                            [f"{100*q['space'][0]:.1f}"])
                    if phase=='extra':
                        simple.append([label,layer,q['n'],q['facts'],*counts('sum mixed no_c','first'),
                             *[f'{100*x:.1f}' for x in counts('sum mixed no_c','macro')]])
    for key,z in [('ordinary',natural),('controls',controls),('space',space),('first',simple),
                  ('joint',applied),('joint_controls',joint_controls)]:
        table('product_'+key,z)

def free_score(key,row,mode,layer):
    o=load(f'{key}_greedy_{mode}_{layer}')
    p=load(f'{key}_product_{mode}_{layer}_original')
    assert o['cases']==rectangles()==p['cases'] and o['meta']==row['meta']
    assert (o['mode'],o['receiver'])==(mode,layer)
    n,b,m,d=np.array(o['cases']).T
    def label(a):return np.array([[o['meta']['digits'][int(v)] for v in str(t)]+o['meta']['nl'] for t in a])
    true={k:label(v) for k,v in zip(['base','X','Y','goal'],[n*b,m*b,n*d,m*d])}
    def assess(z):
        answers={k:(v==true.get(k,true['goal'])).all(1) for k,v in z['ids'].items()}
        return np.logical_and.reduce([answers[k] for k in true]),answers
    ok,y=assess(o)
    orig,w=assess(p)
    names=['J','sum','mixed','no_c','matched']
    if mode=='natural':assert o['ids']['J']==o['ids']['goal']
    assert set(y)==set(names)|set(true)
    out=dict(n=int(ok.sum()),same_eligible=int((ok&orig).sum()),arms={})
    for k in names:
        out['arms'][k]=dict(correct=int((ok&y[k]).sum()),raw=int(y[k].sum()),
          same=int((y[k]==w[k]).sum()),gain=int((ok&y[k]&~y['sum']).sum()),loss=int((ok&~y[k]&y['sum']).sum()))
    return out

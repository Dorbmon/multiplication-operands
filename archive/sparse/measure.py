"""Recompute the development choice, per-length outcomes and coverage."""
import json,sys,gzip
import numpy as np
from sparsity import (ROOT,DATA,BLOCKS,WIDTH,SEEDS,SIZES,TAGS,PROMPTS,load,statistics,candidates,select,
                      alternatives,rows,batches,score)

def count(x):return int(np.count_nonzero(x))
def table(name,rows):
    (ROOT.parent/'tables'/('sparse_'+name+'.tex')).write_text(''.join(' & '.join(map(str,r))+r' \\'+'\n'for r in rows))

def verify_rank(r):
    assert r['prefix']==PROMPTS[0]and r['meta']['model']=='Qwen/Qwen2.5-0.5B'
    assert r['rows']==list(map(list,rows('dev'))) and len(r['rows'])==1370
    assert r['bs']==64 and r['steps']==16
    for p,(i,g) in zip(r['parts'],batches('dev',r['bs']),strict=True):
        assert len(g)==len(p['sum'])==len(p['first'])==len(p['last'])
    a,b,v=(np.concatenate([p[k]for p in r['parts']])for k in ('first','last','sum'))
    discrepancy=max(p['discrepancy']for p in r['parts'])
    err=np.linalg.norm(v-(b-a))/np.linalg.norm(b-a)
    assert discrepancy<1 and err<.005
    return dict(first=float(a.mean()),last=float(b.mean()),error=float(err),logit=discrepancy)

def verify(t,rank,split,tag):
    assert t['tag']==tag and t['meta']==rank['meta']
    assert t['prefix']==PROMPTS[int(tag=='alternate')]
    assert t['rows']==list(map(list,rows(split)))
    clean=t['ids']['clean']
    assert clean==t['ids']['null']
    for h,y in t['ids'].items():
        a=np.asarray(y)
        assert a.shape==(len(t['rows']),4)and a.min()>=0
        assert a.dtype.kind=='i'
    return t['ids']

def development(rank,stats):
    dev=load('dev')
    y=verify(dev,rank,'dev','dev')
    sets=candidates(stats['integral'])
    assert set(y)==set(sets)|{'clean','null','full','target'}
    assert y['full']==y['layer4864']==y['global4864']
    d=select(y)
    assert d==dev['selection']
    table('dev',[[k,*[r[field]for r in d['records']if r['k']==k for field in ['hit','kept']]]for k in SIZES])
    return d,dev['bs']

def analyze(ids,ps,active):
    ok,hits,base=score(ids,ps)
    n,b,d=np.array(ps).T
    y=n*d
    first=np.where(y>99,y//100,y//10)+15
    valid=ok&active
    clean=count(active&base['clean'])
    out=dict(total=count(active),eligible=count(valid),left=len(set(n[valid])),
             clean=clean,target=count(active&hits['target']),scores={},changes={})
    for key,goal in hits.items():
        prediction=np.asarray(ids[key])
        length=np.where(y>99,3,2)
        stop=(prediction==198)
        predicted_length=np.where(stop.any(1),stop.argmax(1),4)
        out['scores'][key]=dict(correct=count(valid&goal),raw=count(active&goal),base=count(valid&base[key]),
              first=count(valid&(prediction[:,0]==first)),early=count(valid&(predicted_length<length)),
              late=count(valid&(predicted_length>length)),kept=count(valid&goal&hits['full']),
              same=count(valid&goal&hits['selected']),lost=count(valid&~goal&hits['full']),
              gained=count(valid&goal&~hits['full']))
    ns,ix=np.unique(n[valid],return_inverse=True)
    size=np.bincount(ix)
    draws=np.random.default_rng(21863).multinomial(len(ns),np.ones(len(ns))/len(ns),10000)
    differences=[('full','direct'),('unrestricted','full'),('selected','full'),('gate','up')]
    differences+=[('selected',k)for k in ['complement','norm','no_e','omit20','h7','h8','prompt','later']]
    for a,v in differences:
        diff=(hits[a].astype(int)-hits[v].astype(int))[valid]
        u=np.bincount(ix,weights=diff)
        out['changes'][a+'-'+v]=dict(gained=count(diff>0),lost=count(diff<0),n=count(valid),
           positive=count(u>0),negative=count(u<0),fraction=float(diff.mean()),
           interval=np.quantile((draws@u)/(draws@size),[.025,.975]).tolist())
    return out

def evaluate(rank,stats,choice,tag):
    t=load(tag)
    y=verify(t,rank,'test',tag)
    assert t['selection']==choice
    pick=choice['winner']
    masks=alternatives(stats,pick)
    assert set(y)==set(masks)|{'clean','target','full','null','unrestricted','direct','no_e','h7','h8',
                             'gate','up','prompt','later'}
    assert y['selected']==y['level'+str(pick['k']) if pick['k']!=WIDTH else 'full']
    ps=t['rows']
    n,b,d=np.array(ps).T
    assert len(n)==4304 and len(set(map(tuple,ps)))==4304
    assert np.array_equal((np.minimum(n*b,n*d)>=100),np.arange(len(n))<2510)
    if tag=='alternate':assert {58,26}.isdisjoint(n)
    subsets={'all':n>0}
    for i,j in [(3,3),(2,2),(2,3),(3,2)]:
        subsets[str(i)+str(j)]=((n*b>=100)==(i==3))&((n*d>=100)==(j==3))
    groups={k:analyze(y,ps,c)for k,c in subsets.items()}
    if tag=='original' and t['bs']==240:
        ref=json.load(gzip.open(ROOT.parent/'links/data/bounded_original.json.gz'))
        assert ref['pairs']==ps[:2510]
        for name,key in [('target','target'),('clean','clean'),('full','tens'),('direct','stack'),('unrestricted','unrestricted')]:
            assert np.array_equal(y[name][:2510],np.array(ref['ids'][key])[:,:4]),name
    return groups

def summarize(rank,stats,d):
    win=d['winner']
    mask=alternatives(stats,win)
    m=mask['selected']
    order=np.argsort(-stats['integral'],axis=1,kind='stable')
    reference=json.load(gzip.open(ROOT.parent/'circuit/data/ranking.json.gz'))['groups']['top']
    out=[]
    for j,k in enumerate(BLOCKS):
        top=order[j,:32]
        alt=np.argsort(-stats['norm'][j],kind='stable')
        v=stats['integral'][j]**2
        out.append(dict(block=k,n=count(m[j]),overlap=count(m[j]&mask['norm'][j]),top=top.tolist(),
                norm_top=alt[:32].tolist(),fraction=float(v[m[j]].sum()/v.sum()),
                indices=np.flatnonzero(m[j]).tolist()))
    table('allocation',[[q['block'],q['n'],q['overlap'],f"{q['fraction']:.3f}",*q['top'][:4]]for q in out])
    return dict(layers=out,overlap20=len(set(out[4]['top'])&set(reference)),
                inside20=count(m[4,reference]))

def tables(res,d):
    panels=[]
    for tag,comp in res.items():
        label={'original':'Original','alternate':'Alternate'}[tag]
        for k in ('33','22','23','32','all'):
            u=comp[k]
            s=u['scores']
            p='All'if k=='all'else f'\u0024{k[0]}'+r'\to '+k[1]+'$'
            row=[label,p,u['total'],u['eligible'],u['left']]
            row+=[s[j]['correct']for j in ('unrestricted','direct','full','selected')]
            row+=[s['selected'][q]for q in ('kept','raw','first','early','late')]
            panels.append(row)
    table('coverage',panels)
    methods={'unrestricted':'Unrestricted','direct':'No late read','full':'All channels','selected':'Selected',
       'complement':'Complement','norm':'Norm','no_e':'No late read','h7':'H7 alone','h8':'H8 alone',
       'gate':'M20 gate','up':'M20 up','prompt':'Prompt only','later':'Later only'}
    for j,s in enumerate(SEEDS):methods['random'+str(s)]='Random '+str(j)
    for j in BLOCKS:methods['omit'+str(j)]='Omit M'+str(j)
    for k in SIZES[:-1]:methods['level'+str(k)]='Width '+str(k)
    methods['direct']='All, no late read'
    methods['no_e']='Selected, no late read'
    detail=[]
    for k,name in methods.items():
        row=[name]
        for x in res.values():
            for panel in ('33','all'):
                y=x[panel]['scores'][k]
                row+=[y[f]for f in ('correct','kept','raw')]
        detail.append(row)
    table('detail',detail)

def main(partial=False):
    r=load('rank')
    diagnostics=verify_rank(r)
    stats=statistics(r['parts'])
    d,bs=development(r,stats)
    a=summarize(r,stats,d)
    print('development',d['n'],d['reference'],d['winner'],[x['n']for x in a['layers']])
    res={}
    for tag in TAGS:
        if partial and not (DATA/(tag+'.json.gz')).exists():continue
        z=res[tag]=evaluate(r,stats,d,tag)
        print(tag,[(k,v['eligible'],v['scores']['full']['correct'],v['scores']['selected']['correct']) for k,v in z.items()])
    tables(res,d)
    out=dict(dev=d,bs=bs,diagnostics=diagnostics,allocation=a,results=res)
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main('--partial'in sys.argv)

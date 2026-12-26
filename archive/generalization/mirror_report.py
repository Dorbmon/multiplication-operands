"""Check both operand orders and the transfers at matched prompts."""
import numpy as np
import json,gzip
from panel_shift import ROOT,DATA,PREFIX,cases
from mirror_plan import plans,sample

def measure(table):
    d=json.load(gzip.open(DATA/'mirror.json.gz'))
    assert d['rows']==list(map(list,sample('test'))) and d['prefix']==PREFIX
    assert d['meta']['model']=='Qwen/Qwen2.5-0.5B'
    assert not {(n,min(b,c),max(b,c))for n,b,c in d['rows']}&{(n,min(b,c),max(b,c))for n,b,c in cases()}
    n,b,c=np.array(d['rows']).T
    def labels(x):return np.array([[15+int(k)for k in str(z)]+[198]for z in x])
    base=labels(n*b)
    target=labels(n*c)
    def count(x):return int(x.sum())
    info={}
    for reverse,k in [(False,'direct'),(True,'reverse')]:
        obj=d['orders'][k]
        assert obj['plans']==plans(reverse)
        y={h:np.array(v)for h,v in obj['ids'].items()}
        assert set(y)==set(obj['plans'])|{'target'}
        assert all(z.shape==base.shape for z in y.values())
        assert np.array_equal(y['base'],y['sham'])
        if not reverse:
            for j,l in [('every','every_answer'),('pair','answer'),('early','base'),('other','other_answer'),
                        ('stop_direct','stop'),('stop_before','first'),('stop_direct_all','stop_all')]:
                assert np.array_equal(y[j],y[l])
        h={m:(z==target).all(1)for m,z in y.items()}
        first={m:z[:,0]==target[:,0]for m,z in y.items()}
        same={m:(z==base).all(1)for m,z in y.items()}
        ok=same['base']&h['target']
        info[k]=(h,first,same,ok)
    common=info['direct'][-1]&info['reverse'][-1]
    out=dict(common=count(common),operands=len(np.unique(n[common])),orders={})
    for k,(h,f,s,ok)in info.items():
        report=out['orders'][k]=dict(n=count(ok),scores={},comparisons={})
        for m in h:
            report['scores'][m]=dict(hit=count(ok&h[m]),first=count(ok&f[m]),base=count(ok&s[m]),shared=count(common&h[m]),
                kept=count(common&s[m]),raw=count(h[m]))
        for a,t in [('answer','early'),('answer','other_answer'),('answer','cross'),('first','stop_direct'),
                    ('first','stop'),('first','first_cross'),('pair','eleven'),('every_answer','answer')]:
            p=(h[a].astype(int)-h[t].astype(int))
            result=report['comparisons'][a+'-'+t]=dict(gain=count(ok&(p==1)),loss=count(ok&(p==-1)),both=count(ok&h[a]&h[t]))
            groups,G=np.unique(n[ok],return_inverse=True)
            delta=np.bincount(G,weights=p[ok])
            size=np.bincount(G)
            w=np.random.default_rng(61025).multinomial(len(groups),np.full(len(groups),1/len(groups)),10000)
            result.update(positive=count(delta>0),negative=count(delta<0),number=len(groups),
                          interval=np.quantile((w@delta)/(w@size),[.025,.975]).tolist())
    names=dict(every='All heads',seven='H7',eight='H8',pair='H7,H8',eleven='H11',other='Other heads',
       early='Before',answer='Answer',every_early='All before',every_answer='All answer',other_early='Rest before',
       other_answer='Rest answer',cross='Cross',opposite='All cross',same='Same',same_all='All same',first='M0',
       stop='Restore',stop_other='Restore rest',stop_all='Restore all',stop_before='Restore before',stop_direct='Restore answer',
       stop_before_all='All before, M0',stop_direct_all='All answer, M0',first_cross='M0 cross',first_same='M0 same')
    rows=[]
    for m,v in names.items():
        rows.append([v,*[out['orders'][k]['scores'][m][p]for k in ['direct','reverse']for p in ['first','hit','base','raw','shared']]])
    table('mirror',rows)
    return out

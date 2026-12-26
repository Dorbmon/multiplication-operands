"""Recompute per-site and head choices for the common arithmetic shift tests."""
import mirror_report
import reverse_report
import adjacent_report
from check import verify
import sys,json
import numpy as np
from panel_shift import (ROOT,DATA,DIGIT,OTHER,TASKS,PREFIX,MODELS,cases,specification,
                         SITES,selections,read,fact)
NAMES={'q25':'Qwen2.5-0.5B','q35s':'Qwen3.5-0.8B','q35m':'Qwen3.5-4B','q35b':'Qwen3.5-9B-Base',
       'g4':'Gemma 4 12B IT','q4':'Qwen4-35B-A3B','sm2':'SmolLM2-1.7B','sm3':'SmolLM3-3B','olmo':'OLMo 2 1B',
       'g41':'Granite 4.1 Base','g42':'Granite 4.2'}
LABELS=dict(zip(TASKS,[r'$n\times b$',r'$n+b$',r'$n-b$',r'$b\times n$',r'$n(40+b)$']))
def count(v):return int(np.count_nonzero(v))

def measure(key,task):
    d=read(key,task)
    rows=cases()
    assert d['rows']==rows and d['task']==task and len(rows)==99
    meta=d['meta']
    assert meta['prefix']==PREFIX and (meta['name'],meta['revision'])=={**DIGIT,**OTHER}[key][:2]
    assert d['selection']==selections()[key] and d['levels']==len(meta['layers'])==len(d['heads'])
    site=SITES[key]
    if key=='q4':assert meta['experts']=='fixed_groups'
    specs=specification(key,d['levels'],d['heads'][site])
    assert d['plans']==json.loads(json.dumps({k:[vars(t)for t in v]for k,v in specs.items()}))
    assert set(d['ids'])==set(d['logits'])==set(specs)|{'target','reference','clean'}
    ids={k:np.asarray(v)for k,v in d['ids'].items()}
    plans=d['tokens']
    assert len(plans)==len(rows)
    verify(key,task,plans)
    for (n,b,c),q in zip(rows,plans):
        x,y=q['start'],q['target']
        assert len(x)==len(y)==q['e']+1
        assert [i for i,(h,k)in enumerate(zip(x,y))if h!=k]==[q['pos']]
        assert (q['pos']<q['e']-1)==(task=='reverse')
        assert q['which']==next(i for i,(h,k)in enumerate(zip(q['base'],q['goal']))if h!=k)
        for field in ('base','goal'):
            assert q[field][-1:]==meta['nl']
    shapes={(q['pos'],q['e'],len(q['base']))for q in plans}
    assert len(shapes)==1
    base,goal=[np.array([q[k]for q in plans])for k in ('base','goal')]
    assert np.all(base[:,-1]==goal[:,-1]) and np.all(np.any(base!=goal,1))
    logits={k:np.asarray(v)for k,v in d['logits'].items()}
    assert all(v.shape==base.shape for v in ids.values())
    assert all(v.shape==(99,2) and np.isfinite(v).all()for v in logits.values())
    assert np.array_equal(ids['reference'][:,0],ids['clean'][:,0])
    for q in ['identity','sham']:
        assert np.array_equal(ids[q],ids['reference'])and np.array_equal(logits[q],logits['reference'])
    hit={k:(a==goal).all(1)for k,a in ids.items()}
    native=(ids['clean']==base).all(1)
    ok=native&hit['target']
    numeric={k:(a[:,:-1]==goal[:,:-1]).all(1)for k,a in ids.items()}
    num_ok=(ids['clean'][:,:-1]==base[:,:-1]).all(1)&numeric['target']
    assert np.all(ok<=num_ok)
    options=np.asarray(rows)
    out=dict(n=count(ok),N=len(rows),multiplicands=len(set(options[ok,0])),baseline=count(native),
             other=count(hit['target']),both_fail=count(~native&~hit['target']),positions=list(next(iter(shapes))),
             first_diff=np.bincount([r['which']for r in plans]).tolist(),site=site,
             number_n=count(num_ok),number_hits=count(num_ok&numeric['v'+str(site)]),
             number_raw=count(numeric['v'+str(site)]))
    scores={}
    for k,x in hit.items():
        margin=logits[k][:,1]-logits[k][:,0]
        scores[k]=dict(hits=count(x&ok),raw=count(x),first=count((ids[k][:,0]==goal[:,0])&ok),
                       margin=float(margin[ok].mean())if ok.any()else 0.,raw_margin=float(margin.mean()),
                       original=count((ids[k]==base).all(1)&ok))
    out['scores']=scores
    def choose(tag,val):
        field='margin'if val=='hits'else 'raw_margin'
        rank=lambda k:(scores[k][val],scores[k][field])
        level=d['levels']
        if tag=='drop':
            res=[scores['R'+str(j)][val]for j in range(level)]+[scores['reference'][val]]
            values=[x-y for x,y in zip(res,res[1:])]
            leader=int(np.argmax(values))
        else:
            names=[tag+str(i) for i in range(level if tag=='v' else d['heads'][site])]
            leader=max(range(len(names)),key=lambda i:rank(names[i]))
            values=[scores[k][val]for k in names]
        best=max(values)
        return dict(site=leader if best>0 else None,top=best,tie=values.count(best),at=values[site]if tag!='head'else None,
                    gap=best-sorted(values)[-2])
    for name in ['drop','v','head']:
        out[name]=choose(name,'hits')
        out[name+'_all']=choose(name,'raw')
    return out
def table(label,rows):
    (ROOT.parent/'tables'/('shift_'+label+'.tex')).write_text(''.join(' & '.join(map(str,r))+r' \\'+'\n'for r in rows))

def save(z):
    rows=[]
    heads=[]
    for key,g in z.items():
        for task,r in g.items():
            label=LABELS[task]
            def winner(k):
                q=r[k]
                if q['site']is None:return '--'
                return str(q['site'])+('$^*$' if q['tie']>1 else '')
            s=r['site']
            c=r['scores']
            v=c['v'+str(s)]
            rows.append([NAMES[key],label,r['n'],winner('drop'),r['drop']['top'],winner('v'),r['v']['top'],s,v['hits'],v['raw'],
                         winner('head'),r['head']['top'],c['pair']['hits'],c['held']['hits']])
            heads.append([NAMES[key],label,r['n'],r['multiplicands'],winner('drop_all'),winner('v_all'),r['v_all']['top'],
                          *[c.get('head'+str(i),{'hits':'--'})['hits']for i in [7,8]],c['pair']['raw'],c['held']['raw']])
    table('main',rows)
    table('raw',heads)
    table('numbers',[[NAMES[key],*[g[t][v] for t in TASKS if t in g
                                   for v in ('number_n','number_hits','number_raw')]]
                     for key,g in z.items() if g])

def main(partial=False):
    z={}
    for key in MODELS:
        z[key]={}
        for t in TASKS:
            if partial and not (DATA/f'{key}_{t}.json.gz').is_file():continue
            z[key][t]=measure(key,t)
    (ROOT/'results.json').write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
    save(z)
    if not partial or (DATA/'mirror.json.gz').exists():
        r=mirror_report.measure(table)
        (ROOT/'mirror.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    if not partial or all((DATA/f'reverse_{p}.json.gz').exists()for p in ('test','screen')):
        r=reverse_report.measure(table)
        (ROOT/'reverse.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    if not partial or (DATA/'adjacent.json.gz').exists():
        r=adjacent_report.measure(table)
        (ROOT/'adjacent.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main('--partial'in sys.argv)

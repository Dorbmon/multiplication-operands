"""Audit all selection and score the free runs for the tokenizer comparisons."""
import sys,json
import numpy as np
from scheme import ROOT,MODELS,load,scan,Local,answer,head_search,selection,sample,rectangles,equals
from checkpoints import PREFIX

def json_data(x):return json.loads(json.dumps(x))
def count(v):return int(np.count_nonzero(v))

def eval_runs(key,mode,meta,site,choice,split):
    o=load(key,mode)
    assert o['meta']==meta and o['stage']==mode and o['site']==site and o['choice']==choice and o['split']==split
    correct={'free':list(map(list,sample('test'))),'equal':equals(),'combine':rectangles()}[mode]
    assert o['cases']==correct
    rows=np.asarray(correct).T
    raw={k:np.asarray(v)for k,v in o['ids'].items()}
    assert all(x.shape==(len(correct),meta['steps'])for x in raw.values())
    assert meta['steps']==2 or meta['steps']==4
    if mode=='combine':
        n,b,m,d=rows
        goals=dict(base=n*b,X=m*b,Y=n*d,goal=m*d)
        numbers=np.asarray(list(goals.values()))
        assert all((np.diff(np.sort(numbers//t%10,axis=0),axis=0)>0).all()for t in [1,10,100])
        assert np.array_equal(raw['sham'],raw['base'])
        target='goal'
    else:
        n,b,d=rows[:3]
        goals=dict(clean=n*b,target=n*d)
        target='target'
        if mode=='equal':
            m=rows[3]
            assert (m*d==n*b).all() and (m!=n).all()
            goals['source']=m*d
            assert np.array_equal(raw['sham'],raw['clean'])
        else:
            assert np.array_equal(raw['suffix_pre'][:,0],raw['target'][:,0])
            assert np.array_equal(raw['suffix_post'][:,0],raw['target'][:,0])
    labels={k:answer(meta,a) for k,a in goals.items()}
    hits={k:{a:(t==v).all(1)for a,v in labels.items()}for k,t in raw.items()}
    ok=np.logical_and.reduce([hits[k][k]for k in goals])
    out=dict(n=count(ok),all=len(correct),left=len(set(n[ok])),arms={})
    for k,h in hits.items():
        best=h[target]
        y=raw[k]
        out['arms'][k]={q:count(ok&v)for q,v in h.items()}
        out['arms'][k].update(raw=count(best),correct=count(ok&best),number=count(ok&(y[:,:-1]==labels[target][:,:-1]).all(1)),
           first=count(ok&(y[:,0]==labels[target][:,0])))
    if mode=='combine':out['triple']=count(ok&hits['left']['X']&hits['right']['Y']&hits['joint']['goal'])
    if mode=='free':
        for k,r in [('pair','best'),('rescue','suffix_post'),('before','after'),('v','vM')]:
            x,y=hits[k][target],hits[r][target]
            out[k+'-'+r]=dict(gains=count(ok&x&~y),losses=count(ok&y&~x))
    return out

def measure(k,partial=False):
    def has(label):return (ROOT/'data'/f'{k}_{label}.json.gz').exists()
    name,rev,w=MODELS[k]
    o=load(k,'dev')
    meta=o['meta']
    assert (meta['name'],meta['revision'],meta['left_width'])==(name,rev,w)
    assert meta['prefix']==PREFIX and len(meta['answers'])==900 and len(set(map(tuple,meta['answers'])))==900
    d=Local(o)
    site=d.select()['edge']
    split=d.select()['split']
    result=dict(L=d.levels,site=site,split=split,dev=count(d.ok),dev_all={h:d.count(h)for h in d.hits})
    for stage,plan in [('dev',scan(d.levels)),('heads',head_search(d))]:
        if partial and not has(stage):return result
        raw=load(k,stage)
        assert raw['meta']==meta and raw['pairs']==list(map(list,sample('dev')))
        assert raw['plans']==json_data({k:[vars(e)for e in l]for k,l in plan.items()})
        assert set(raw['ids'])==set(raw['digit_logits'])==set(plan)|{'reference','target','clean'}
        assert all(raw['ids'][k]==o['ids'][k]for k in ['clean','target','reference'])
        if stage=='dev':assert raw['ids']['sham']==raw['ids']['reference']
        else:
            assert raw['ids'][f'full{site}']==o['ids'][f'v{site}']
            h=Local(raw)
            result['choice']=selection(d,h)[site]
    for stage in ['free','combine','equal']:
        if not partial or has(stage):
            result[stage]=eval_runs(k,stage,meta,site,result['choice'],split)
    return result

def table(name,rows):
    text=''.join(' & '.join(map(str,r))+r' \\'+'\n'for r in rows)
    (ROOT.parent/'tables'/('whole_'+name+'.tex')).write_text(text)

def save(data):
    main=[]
    extras=[]
    first=[]
    labels={'sm2':'SmolLM2-1.7B','sm3':'SmolLM3-3B','olmo':'OLMo 2 1B',
        'g41':'Granite 4.1 Base','g42':'Granite 4.2'}
    for k,r in data.items():
        if 'free'not in r:continue
        label=labels[k]
        q=r['free']
        a=q['arms']
        main.append([label,r['L'],r['split'],r['site'],','.join(map(str,r['choice']['order'][:2])),r['choice']['receiver'],
                q['n'],*[a[h]['correct']for h in ['before','after','best','pair','rest','v','vM']]])
        first.append([label,q['n'],*[a[h]['correct']for h in ['vE','vL','suffix_pre','suffix_post','rescue']],
                 a['suffix_post']['number'],*[a[h]['raw']for h in ['before','after','v']]])
        if 'equal'not in r:continue
        c=r['combine']
        a=c['arms']
        e=r['equal']
        extras.append([label,c['n'],a['left']['X'],a['right']['Y'],a['joint']['goal'],c['triple'],
            a['add']['goal'],a['norm']['goal'],e['n'],*[e['arms'][k]['correct'] for k in ['direct','same_product','pair']],e['arms']['same_right']['clean']])
    table('main',main)
    table('timing',first)
    table('more',extras)

if __name__=='__main__':
    results={}
    for k in sys.argv[1:] or MODELS:
        r=results[k]=measure(k,bool(sys.argv[1:]))
        print(k,r['dev'],r['site'],r['split'],r.get('free',{}).get('n'),r.get('combine',{}).get('n'),r.get('equal',{}).get('n'))
    save(results)
    if not sys.argv[1:]:(ROOT/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')

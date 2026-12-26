"""Verify weight-based forecasts and score both timing measurements independently."""
from collections import defaultdict
from hashlib import sha256
import json
import numpy as np

from design import ALL,EXTRA,HERE,ROOT,WHOLE
from predict import read,document,LOCK,winners
import scheme,scoring
import stability
from panel import sample
from checkpoints import PREFIX
from scoring import Scores,rank_heads,directly
from plans import Edit,scan,heads,test

LABELS=dict(zip(ALL,["Qwen2.5 0.5","Qwen3.5 0.8","Qwen3.5 4","Qwen3.5 9",
    "Gemma 4 12","Qwen4 35","SmolLM2","SmolLM3","OLMo 2","Granite 4.1","Granite 4.2",
    "Qwen2.5 1.5","Qwen3.5 2"],strict=True))
def flatten(y):return json.loads(json.dumps(y))
def write(name,rows):
    (ROOT/'tables'/f'forecast_{name}.tex').write_text(''.join(' & '.join(map(str,line))+r' \\'+'\n' for line in rows))

def check(s,pairs,k,win,expected):
    o=s.o
    assert o['forecast']==win
    meta=o['meta']
    assert (meta['name'],meta['revision'])==ALL[k]
    assert meta['prefix']==PREFIX and meta['dtype']=='bfloat16'
    assert meta['digits']==list(range(15,25)) and meta['nl']==[198] and meta['bos']==[]
    assert np.all(s.native_first)
    assert o['pairs']==flatten(pairs)
    assert o['plans']==flatten({n:[vars(e) for e in row] for n,row in expected.items()})
    assert set(o['ids'])==set(o['digit_logits'])==set(expected)|(
          {'reference','clean','target'} if len(pairs)==54 else {'reference','clean','target','other','same'})
    for name,y in o['ids'].items():
        assert np.shape(y)==(len(pairs),4) and np.shape(o['digit_logits'][name])==(len(pairs),10)
        assert np.isfinite(o['digit_logits'][name]).all()
        if name=='identity' or name.startswith('sham'):
            assert y==o['ids']['reference']

def prospective(k,dev,pred,tab):
    check(dev,sample('dev'),k,pred,scan(dev.levels))
    hs=Scores(scoring.load(k+'_heads'))
    plans=heads(dev)
    if f'full{pred}' not in plans:
        plans[f'full{pred}']=[Edit(pred,'v')]
        plans[f'sham{pred}']=[Edit(pred,'v',src=0)]
        for h in range(dev.o['heads'][pred]):
            plans[f'h{pred}_{h}']=[Edit(pred,'v',(h,))]
    check(hs,sample('dev'),k,pred,plans)
    for x in ('reference','target','clean'):
        assert hs.o['ids'][x]==dev.o['ids'][x]
    selected=rank_heads(dev,hs)
    result=Scores(scoring.load(k+'_test'))
    check(result,sample('test'),k,pred,test(dev,selected))
    free=scoring.load(k+'_free')
    sel=dev.select()
    i=sel['edge']
    assert free['forecast']==pred and free['site']==i and free['split']==sel['split']
    assert free['meta']==dev.o['meta']==result.o['meta']==hs.o['meta']
    assert free['selected']==result.o['selection']==flatten(selected)
    assert free['receiver']==selected[i]['receiver']
    assert all(np.shape(row)==(200,4) for row in free['ids'].values())
    for b in sorted(set(selected)|{pred}):
        assert hs.o['ids'][f'full{b}']==dev.o['ids'][f'v{b}']
        tests=[hs.count(f'h{b}_{h}') for h in range(dev.o['heads'][b])]
        tab['heads'].append([LABELS[k],b,hs.count(f'full{b}'),*tests,*(["--"]*(12-len(tests)))])
    results=directly(k)
    st=results['stability']=stability.one(dev,hs)
    tab['sensitivity'].append([LABELS[k],st['blocks'],st['eligible_blocks'],
         *[(st['worst'][z]['threshold'] or '--') for z in ('drop','read')],
         *[st[z] for z in ('drop','value','same','best','pairs','receiver')]])
    s=results['arms']
    a,b=selected[i]['order'][:2]
    parts=['before','after','temporary','v','best','second','pair','rest','vM']
    for mode,label in [('correct','Both'),('unfiltered','All'),('same','Agree')]:
        n=results['n'] if mode=='correct' else 200
        tab['test'].append([LABELS[k],i,a,b,selected[i]['receiver'],label,n,*[s[j][mode] for j in parts]])
    print(k,results['n'],'heads',a,b,selected[i]['receiver'],[s[j]['correct'] for j in parts])
    return results

def main():
    assert document().split('## SHA-256')[0]==LOCK.read_text().split('## SHA-256')[0]
    assert (HERE/'PREDICTIONS.sha256').read_text()==sha256(LOCK.read_bytes()).hexdigest()+'  geometry/PREDICTIONS.md\n'
    assert document().split('geometry/data/grams.json')[0]==LOCK.read_text().split('geometry/data/grams.json')[0]
    tab=defaultdict(list)
    out={}
    for k,rows in read().items():
        if k in EXTRA:scoring.DATA=HERE/'data'
        dev=scheme.Local(scheme.load(k,'dev')) if k in WHOLE else Scores(scoring.load(k+'_dev'))
        assert dev.o['pairs']==flatten(sample('dev'))
        assert dev.ok.any() and dev.levels>=max(rows,default=-1)+1
        L=dev.levels
        r=[dev.count('R'+str(i)) for i in range(L)]+[dev.count('reference')]
        fall=[a-b for a,b in zip(r,r[1:])]
        expected=dev.select()
        edge=expected['edge']
        split=expected['split']
        assert split==int(np.argmax(fall))
        assert edge==max(range(L),key=lambda i:dev.rank('v'+str(i)))
        order=sorted(rows,key=lambda i:(-rows[i]['primary'],i))
        def rank(i):return order.index(i)+1 if i in rows else '--'
        w=winners(rows)
        pred=w.get('primary')
        out[k]=dict(winners=w,split=split,read=edge,n=int(dev.ok.sum()),weights=rows,
                    rank=rank(edge),L=L,profile=[])
        score=f"{rows[pred]['primary']:.4f}" if rows else '--'
        key='new' if k in EXTRA else 'known'
        tab[key].append([LABELS[k],L,len(order),*([*w.values()] if w else ['--']*4),score,
                         split,edge,rank(edge),int(dev.ok.sum()),dev.count('v'+str(pred)) if w else '--',dev.count('v'+str(edge))])
        print(k,pred,'vs',split,edge,'rank',rank(edge))
        for i in range(L):
            votes,margin=dev.rank('v'+str(i))
            row=[i,r[i],r[i+1],fall[i],dev.count('temp'+str(i)),votes,round(margin,6)]
            out[k]['profile'].append(row)
            if k in EXTRA:
                stat=f"{rows[i]['primary']:.4f}" if i in rows else '--'
                tab[k].append([*row[:-1],f"{margin:.2f}",stat,rank(i)])
        if k in EXTRA:out[k]['test']=prospective(k,dev,pred,tab)
    for k,t in tab.items():write(k,t)
    (HERE/'scores.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()

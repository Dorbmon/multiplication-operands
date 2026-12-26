"""Offline evaluation of reference identity, arithmetic and error overlap."""
import compact_report
import json,gzip
from pathlib import Path
import numpy as np
from plan import grid,basic
ROOT=Path(__file__).resolve().parent
def load(key):
    return json.load(gzip.open(ROOT/'data'/f'{key}.json.gz'))
def table(name,rows):
    text=''.join(' & '.join(str(s)for s in row)+r' \\'+'\n'for row in rows)
    (ROOT.parent/'tables'/f'upper_{name}.tex').write_text(text)
def unpack(tokens):
    stop=next((i+1 for i,v in enumerate(tokens)if v==198),len(tokens))
    return tuple(tokens[:stop])
def target(number):
    return tuple(15+int(v)for v in str(number))+(198,)
def count(a):return int(np.sum(a))
def evaluate(rows,ids):
    n,b=np.asarray(rows).T
    prod=n*b
    truth=list(map(target,prod))
    long=prod>=100
    lines={k:list(map(unpack,v))for k,v in ids.items()}
    assert all(np.shape(tokens)==(len(n),4)for tokens in ids.values())
    ok={k:np.array([x==t for x,t in zip(v,truth)])for k,v in lines.items()}
    clean=ok['native']
    result={}
    for k,q in ok.items():
        agree=np.array([x==t for x,t in zip(lines[k],lines['native'])])
        assert np.all(agree[q&clean])
        prefix=[count([v[:i]==t[:i]for v,t in zip(lines[k],truth)])for i in (1,2,3,4)]
        result[k]=dict(n=len(n),correct=count(q),short=count(q&~long),long=count(q&long),
           kept=count(q&clean),lost=count(~q&clean),gained=count(q&~clean),prefix=prefix,
           same=count(agree),errors=count(agree&~q),by_tens={str(t):[count(q&(n//10==t)),count(n//10==t)]for t in np.unique(n//10)})
        assert result[k]['correct']==prefix[-1]
    return result,ok
def describe(stage):
    o=load('upper_'+stage)
    assert o['rows']==grid(stage) and o['anchors']==grid('background') and o['development']==grid('dev')
    assert set(map(tuple,o['anchors']))<=set(map(tuple,grid('dev')))
    assert o['plans']==json.loads(json.dumps(basic()))
    assert set(o['ids'])=={'native','validation'}|set(o['plans'])
    assert o['ids']['native']==o['ids']['validation']
    ref=json.load(gzip.open(ROOT.parent/'circuit/data/decoder.json.gz'))
    assert o['meta']==ref['meta'] and o['rows']==ref['test' if stage=='test'else 'training']
    assert o['prefix']=='23*4=92\n67*5=335\n'
    assert len(set(map(tuple,o['ids']['pair_null'])))==1
    assert o['ids']['pair_null']==o['ids']['digit_null']
    scores,hits=evaluate(o['rows'],o['ids'])
    stem='pair_history_'
    compare={}
    for a,b in [(stem+'first_kv',stem+'other_kv'),(stem+'first_kv',stem+'first_v'),(stem+'first_kv','digit_history_first_kv'),
                 (stem+'first_kv','pair_token_first_kv'),('pair_seven',stem+'first_v')]:
        x,y=hits[a],hits[b]
        compare[a+'-'+b]=dict(gain=count(x&~y),loss=count(y&~x),both=count(x&y))
    return dict(arms=scores,contrasts=compare)
def save(stats):
    rows=[]
    for name,tag in [('Ordinary','native'),('Constant','pair_null'),
                     ('All layers','pair_history_all_kv'),('Later layers','pair_history_other_kv'),
                     ('Keys','pair_history_first_k'),('Values','pair_history_first_v'),
                     ('Keys and values','pair_history_first_kv'),('Last token','pair_token_first_kv'),
                     ('Digit means','digit_history_first_kv'),('Additive','add_history_first_kv'),
                     ('Seven reads','pair_seven'),('Four reads','pair_four')]:
        t=stats['test']['arms'][tag]
        rows.append([name,stats['dev']['arms'][tag]['correct']]+[t[h] for h in ['short','long','correct','kept','gained','same','errors']])
    table('base',rows)
def main():
    stats={split:describe(split)for split in ['dev','test']}
    assert not (set(map(tuple,grid('dev')))&set(map(tuple,grid('test'))))
    save(stats)
    if (ROOT/'data/compact.json.gz').exists():stats['compact']=compact_report.measure(load,evaluate,table)
    if (ROOT/"data/later.json.gz").exists():stats["later"]=compact_report.later(load,evaluate,table)
    if (ROOT/"data/pruned_new.json.gz").exists():
        import backward_report
        stats["backward"]=backward_report.analyze(load,evaluate,table)
    (ROOT/'results.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()

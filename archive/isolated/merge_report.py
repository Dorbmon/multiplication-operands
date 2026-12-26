"""Locate differences in first-token behavior when delaying the joint computation."""
import json,sys
import numpy as np
from design import grid,name,load,ROOT,DATA,BACKGROUNDS,PROMPTS,SITES
def numbers(v):return int(np.count_nonzero(v))

def check(tag,key):
    earlier=load(tag)
    x=load('merge_'+tag)
    for fld in ('meta','bs','reference','site','grid'):assert x[fld]==earlier[fld]
    i,j,*_=SITES[key]
    assert x['grid']==grid() and x['site']==list(SITES[key])
    reference=earlier['runs']['pair']['results']
    l,b=np.array(x['grid']).T
    digits=np.array(x['meta']['digits'])
    p=l*b
    h=np.array([int(str(q)[0])for q in p])
    target=digits[h]
    keep=p>=100
    strict=keep&(b!=x['reference'][1])
    assert len(p)==539 and numbers(keep)==398
    groups,indices=np.unique(l[keep],return_inverse=True)
    rng=np.random.default_rng(105220)
    weights=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),10000)
    denominator=weights@np.bincount(indices)
    def compare(a,v):
        d=a[keep].astype(float)-v[keep].astype(float)
        c=(weights@np.bincount(indices,weights=d))/denominator
        return dict(wins=numbers(d>0),losses=numbers(d<0),diff=float(d.mean()),
                    interval=np.quantile(c,[.025,.975]).tolist())
    def response(y,s):
        pred=np.asarray(y)
        scores=np.array(s)
        assert pred.shape==p.shape and pred.min()>=0
        assert scores.shape==(len(p),10)and np.isfinite(scores).all()
        good=np.isin(pred,digits)
        assert np.array_equal(pred[good],digits[scores.argmax(1)[good]])
        expected=scores[np.arange(len(p)),h]
        scores[np.arange(len(p)),h]=-np.inf
        margin=(expected-scores.max(1))[keep].mean()
        same=pred==target
        return same,dict(hits=numbers(same&keep),strict=numbers(same&strict),
                         all=numbers(same),margin=float(margin))
    joint,top=response(reference['joint']['ids'],reference['joint']['logits'])
    native=np.array(earlier['clean'])==target
    out=dict(joint=top,native=numbers(keep&native),strict=numbers(strict),groups=len(groups),runs={})
    assert list(x['runs'])==['anchor','mean']
    blocks=range(i,len(x['meta']['layers']))
    for cut,tests in x['runs'].items():
        assert list(tests)==list(map(str,blocks))
        study=out['runs'][cut]={}
        last={}
        for t in blocks:
            q=tests[str(t)]
            assert list(q)==['sum','mix','pre','before','through']
            res=study[str(t)]=dict(live={},direct={})
            correct={}
            for n,d in q.items():
                correct[n],res['live'][n]=response(d['ids'],d['logits'])
                _,res['direct'][n]=response(d['direct'],d['direct_logits'])
                if cut=='anchor'and t==j and n in ('sum','mix','pre'):assert d==reference[n]
                if t==blocks[-1]:assert d['ids']==d['direct']and d['logits']==d['direct_logits']
            if t==i:assert q['through']==q['mix']
            res['effect']=compare(correct['mix'],correct['sum'])
            res['cost']=compare(last.get('before',joint),correct['before'])
            res['versus']=compare(correct['mix'],joint)
            res['direct_effect']=compare(np.array(q['mix']['direct'])==target,np.array(q['sum']['direct'])==target)
            last=correct
    return out
def rows(stem,body):
    path=ROOT.parent/'tables'/('merge_'+stem+'.tex')
    path.write_text(''.join(' & '.join(map(str,r))+r' \\'+'\n'for r in body))

def tables(out):
    focus=[]
    for key,(_,site,*_)in SITES.items():
        block=[]
        for p in PROMPTS:
            s=[out[name(key,p,a)]for a in BACKGROUNDS]
            ref=s[0]['runs']['mean']
            for a,q in zip(BACKGROUNDS,s):
                b=['2.5'if key=='q25'else'3.5','O'if p=='original'else 'F',
                   '24'if a=='small'else'86',q['native'],q['joint']['hits']]
                for cut in ['anchor','mean']:
                    v=q['runs'][cut][str(site)]
                    w=v['live']
                    c=v['effect']
                    focus.append([*b,'A'if cut=='anchor'else'M',
                             *[w[k]['hits']for k in ('before','sum','mix','pre','through')],
                             c['wins'],c['losses'],*[f'{100*z:.1f}'for z in c['interval']]])
            for layer in ref:
                r=['O'if p=='original'else'F',layer]
                for q in s:
                    e=q['runs']['mean'][layer]
                    r+=[e['live'][k]['hits']for k in ('before','sum','mix','pre','through')]
                    r+=[e['direct'][k]['hits']for k in ('sum','mix')]
                block.append(r)
        rows(key,block)
    rows('summary',focus)
def main(partial=False):
    out={}
    for k,(_,focus,*_)in SITES.items():
        for p in PROMPTS:
            for anchor in BACKGROUNDS:
                tag=name(k,p,anchor)
                if partial and not (DATA/('merge_'+tag+'.json.gz')).exists():continue
                v=out[tag]=check(tag,k)
                print(tag,v['native'],v['joint']['hits'])
                for mode,r in v['runs'].items():
                    print(mode,[(int(j),*[t['live'][a]['hits']for a in ('before','sum','mix','pre','through')])for j,t in r.items()])
    if len(out)==8:tables(out)
    (ROOT/'merge_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main('--partial'in sys.argv)

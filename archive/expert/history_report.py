"""Account for gains, losses and all subset sizes in the Qwen4 units calculation."""
import json
from math import comb
import sys

import numpy as np

from history_plan import (BITS,COUNT,END,E_ONLY,H_ONLY,ROOT,DATA,PROMPTS,rows,table,
                          inputs,decode)
from checkpoints import MODELS


SIZE=np.array([i.bit_count() for i in range(COUNT)])
SINGLES=[1<<j for j in range(len(BITS))]
FOCUS=[0,E_ONLY,H_ONLY,END,*SINGLES,*(END-j for j in SINGLES)]
LABELS=['Keep','E','H','Reset',*BITS,*['no '+k for k in BITS]]


def write(key,lines):
    (ROOT.parent/'tables'/('history_'+key+'.tex')).write_text(
        ''.join(' & '.join(map(str,r))+r' \\'+'\n' for r in lines))


def effects(left,take):
    _,index=np.unique(left[take],return_inverse=True)
    index=index.reshape(-1)
    counts=np.bincount(index)
    sample=np.random.default_rng(420516).integers(len(counts),size=(10000,len(counts)))
    def evaluate(x,y):
        d=x[take].astype(int)-y[take].astype(int)
        total=np.bincount(index,weights=d)
        boot=total[sample].sum(1)/counts[sample].sum(1)
        return [int((d>0).sum()),int((d<0).sum()),float(100*d.mean()),
                *(100*np.quantile(boot,[.025,.975])).tolist()]
    return evaluate


def shapley(y):
    assert y.shape==(COUNT,)
    ans=[]
    for bit in SINGLES:
        j=np.flatnonzero((np.arange(COUNT)&bit)==0)
        weights=np.array([1/(len(BITS)*comb(len(BITS)-1,i)) for i in range(len(BITS))])
        ans.append(float((weights[SIZE[j]]*(y[j+bit]-y[j])).sum()))
    assert np.isclose(sum(ans),float(y[END]-y[0]))
    return ans


def evaluate(tag,frozen=None):
    meta,digest,raw,ref,logits=inputs(tag)
    a=table('history_q4_'+tag)
    assert a['meta']==meta and a['tag']==tag and a['rows']==rows() and a['digest']==digest
    assert list(BITS)==a['bits'] and len(BITS)==13 and COUNT==8192
    assert (meta['name'],meta['revision'])==MODELS['q4']
    vocab=np.array(meta['digits']+meta['nl'])
    assert len(set(vocab))==11 and meta['experts']=='fixed_groups' and meta['dtype']=='bfloat16'
    assert [p['n'] for p in a['parts']]==[min(147-i,a['groups']) for i in range(0,147,a['groups'])]
    checks=[]
    batches=[]
    all_digits=0
    for p in a['parts']:
        n=p['n']
        ids=decode(p['ids'],'<i4',(COUNT,n,4))
        assert (ids>=0).all() and (ids<248320).all()
        # Every token is chosen over the full vocabulary. Check its
        # consistency with the independently archived digit logits.
        bits=decode(p['scores'],'<u2',(COUNT,n,4,11))
        z=(bits.astype('<u4')<<16).view('<f4')
        assert np.isfinite(z).all()
        digit=np.isin(ids,vocab)
        order=np.argsort(vocab)
        winner=vocab[order][z[...,order].argmax(-1)]
        assert np.array_equal(ids[digit],winner[digit])
        all_digits+=int(digit.sum())
        checks.append(p['checks'])
        assert p['checks']==[min(214,4*n*(2+k)) for k in [2,8,32,128,512,2048,8192]]
        j=sum(x.shape[1] for x in batches)
        assert np.array_equal(ids[[0,-1]],ref[:,j:j+n,:,2])
        assert np.array_equal(z[[0,-1]],logits[:,j:j+n,:,2])
        batches.append(ids)
    ids=np.concatenate(batches,1)
    assert ids.shape==(8192,147,4)
    n,b,d,m,r,e=np.asarray(rows()).T
    p,q,s,t=n*b,n*d,m*e,r*e
    read=np.stack([p,q,p,q],1)
    donor=np.stack([s,s,t,t],1)
    assert np.all(read%10!=donor%10)
    def tok(x):
        return vocab[np.stack((x//100,x//10%10,x%10,np.full_like(x,10)),axis=-1)]
    clean=(raw[:4]==tok(np.stack((p,q,s,t)))).all((0,2))&(raw[4]==tok(q)).all(1)
    good=(ref[0,:,:,:2]==tok(donor)[:,:,:2]).all(2)&clean[:,None]
    u=(ids==vocab[read%10])
    v=(ids==vocab[donor%10])
    assert not np.any(u&v)
    status=dict(n=147,clean=int(clean.sum()),prefix=int(good.sum()),groups=int(good.all(1).sum()),
                checks=np.sum(checks,axis=0).tolist(),valid=all_digits,sets={})
    results=status['sets']
    for name,take in [('raw',np.ones_like(good)),('matched',good)]:
        y=(u&take).sum((1,2))
        z=(v&take).sum((1,2))
        all4=((u&take).all(2)).sum(1)
        compare=effects(np.broadcast_to(n[:,None],take.shape),take)
        focus={}
        for label,j in zip(LABELS,FOCUS,strict=True):
            x=u[j]
            focus[label]=dict(index=j,scores=[int(w[j]) for w in (y,z,all4)],
                              vs_keep=compare(x,u[0]),vs_reset=compare(x,u[END]))
        interaction=(u[END].astype(int)-u[E_ONLY].astype(int)-u[H_ONLY].astype(int)+u[0].astype(int))
        assert abs(interaction).max()<=2
        inter=compare(interaction,np.zeros_like(interaction))
        phi=[shapley(w) for w in (y,z,all4)]
        frontier=[]
        for k in range(14):
            mask=np.flatnonzero(SIZE==k)
            first=int(mask[y[mask].argmax()])
            assert len(mask)==comb(13,k)
            locked=first if frozen is None else frozen[name]['frontier'][k]['winner']
            assert locked in mask
            frontier.append(dict(size=k,count=len(mask),low=int(y[mask].min()),mean=float(y[mask].mean()),
                                 high=int(y[first]),winner=first,fixed=locked,score=int(y[locked]),
                                 donor=int(z[locked]),four=int(all4[locked])))
        results[name]=dict(n=int(take.sum()),left=len(np.unique(n[take.any(1)])),focus=focus,phi=phi,
                           interaction=inter,compare=compare(u[E_ONLY],u[H_ONLY]),frontier=frontier,
                           scores=np.stack([y,z,all4],1).tolist())
        print(tag,name,int(take.sum()),[focus[k]['scores'] for k in LABELS[:4]],
              [round(h,1) for h in phi[0]],max(y),flush=True)
    return status


def fmt(v):return f'{round(v,1) or 0.:.1f}'


def main(partial=False):
    summary,focus,phi,paths,grid=[],[],[],[],[]
    result={}
    for tag in PROMPTS:
        if partial and not (DATA/f'history_q4_{tag}.json.gz').exists():continue
        frozen=result.get('original',{}).get('sets')
        out=result[tag]=evaluate(tag,frozen)
        lead=tag[0].upper()
        summary.append([lead,out['clean'],out['prefix'],out['groups'],out['valid'],*out['checks']])
        u=out['sets']
        for label in LABELS:
            line=[lead,label]
            for rec in u.values():
                q=rec['focus'][label]
                line+=q['scores']+q['vs_keep'][:2]+q['vs_reset'][:2]
            focus.append(line)
        for j,k in enumerate(BITS):
            phi.append([lead,k,*[fmt(x[j]) for rec in u.values() for x in rec['phi']]])
        for name,rec in u.items():
            pairs={k+' vs K':rec['focus'][k]['vs_keep'] for k in ('E','H','Reset')}
            pairs.update({'E vs H':rec['compare'],'Interaction':rec['interaction']})
            for k,d in pairs.items():
                paths.append([lead,name,rec['n'],rec['left'],k,*d[:2],*[fmt(x) for x in d[2:]]])
        for row in u['matched']['frontier']:
            grid.append([lead,row['size'],row['count'],row['low'],fmt(row['mean']),row['high'],
                         row['winner'],row['fixed'],row['score'],row['donor'],row['four']])
    for k,lines in [('summary',summary),('effects',phi),('paths',paths),('grid',grid),
                    ('original',focus[:30]),('fresh',focus[30:])]:write(k,lines)
    (ROOT/'history.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':main('--partial' in sys.argv)

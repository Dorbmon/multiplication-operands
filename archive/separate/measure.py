"""Independently rescore the digit exchanges and the additive controls."""
import json,sys
import numpy as np
from layout import (ROOT,DATA,PREFIXES,LAYERS,EXCHANGE,FORWARD,VERIFY,TEMPLATES,
                    panels,locations,prompts,label,table)
from scoring import load

def count(x):return int(np.count_nonzero(x))

def ci(levels,keep,seed):
    names,indices=np.unique(levels[keep],axis=0,return_inverse=True)
    weights=np.random.default_rng(seed).multinomial(len(names),np.ones(len(names))/len(names),10000)
    sizes=np.bincount(indices)
    def compare(x,y):
        s=(x.astype(float)-y.astype(float))[keep]
        r=(weights@np.bincount(indices,weights=s))/(weights@sizes)
        return dict(n=len(s),groups=len(names),gain=count(s>0),loss=count(s<0),mean=float(s.mean()),
                 interval=np.quantile(r,[.025,.975]).tolist())
    return compare

def score(key,level,prefix):
    tag=label(key,level,prefix)
    t=table(tag)
    assert t['grid']==list(map(list,prompts()))and t['site']==level
    assert t['meta']==dict(load(key+'_dev')['meta'],prefix=PREFIXES[prefix])
    r,s=panels()
    assert t['rectangles']==r.tolist()and t['paired']==s.tolist()
    a=locations(r)
    x=locations(s)
    f,q,b=x.transpose(1,0,2)
    assert np.array_equal(f[::2],q[1::2])and np.array_equal(f[1::2],q[::2])
    p=np.array(prompts()).prod(1)//100
    assert np.array_equal(p[f[:,:3]],p[q[:,:3]]) and (p[f[:,3]]!=p[q[:,3]]).all()
    assert np.array_equal(p[f],p[b])
    assert np.all(np.diff(np.sort(p[a],1),axis=1)>0)
    digit=np.array(t['meta']['digits'])
    y=digit[p]
    native=np.array(t['obs']['native'])
    assert native.shape==(len(y),)
    correct=native==y
    obs={}
    if key=='q4':
        index=np.array(t['obs']['index'])
        n=(index==135).any(1)
        assert index.shape==(len(y),8)
        obs=dict(present=count(n),all_rect=count(n[a].all(1)),left=count(n[(np.arange(len(y))%10)==1]))
    def inspect(name,labels,ix):
        v=t[name]
        ids={k:np.asarray(val)for k,val in v['ids'].items()}
        logits={k:np.asarray(val)for k,val in v['scores'].items()}
        assert tuple(ids)==tuple(logits)==labels
        assert np.array_equal(ids['same'],native[ix])
        for k,m in ids.items():
            assert m.shape==(len(ix),)and m.min()>=0
            z=logits[k]
            assert z.shape==(len(ix),10)and np.isfinite(z).all()
            d=np.isin(m,digit)
            assert np.array_equal(m[d],digit[z[d].argmax(1)])
        for k,m in v['angles'].items():
            h,g,c=np.asarray(m).T
            assert h.shape==(len(ix),) and h.min()>=0 and g.min()>=0
            assert np.isfinite(m).all() and np.abs(c).max()<1.0001
        return ids,logits
    ids,logits=inspect('exchange',EXCHANGE,f[:,3])
    if prefix=='original':
        if key=='q4':
            from plan import table as earlier
            baseline=earlier(prefix)['cross']
            prev=baseline['scores']
            change='mixed'
        else:
            baseline=load(f'{key}_swap_{level}')
            prev=baseline['digit_logits']
            change='change'
        checks={}
        for k,tgt in [('same','same'),('whole','whole'),('actual',change),('delete','delete'),
                      ('prior_control','control'),('prior_size','matched')]:
            assert np.array(baseline['ids'][tgt]).shape==ids[k].shape
            checks[k]=dict(tokens=count(ids[k]!=baseline['ids'][tgt]),
                    logits=count(logits[k]!=prev[tgt]),
                    max=float(np.max(np.abs(logits[k]-prev[tgt]))))
        obs['agreement']=checks
    a0=f[:,3]
    g=q[:,3]
    ok=correct[a0]&correct[g]
    strict=correct[x[:,:2]].all((1,2))
    assert (ok[::2]==ok[1::2]).all()and(strict[::2]==strict[1::2]).all()
    eligible=ok[::2]
    cmp=ci(p[f[::2,:3]],eligible,7386)
    def margin(v):
        index=np.arange(len(v))
        return v[index,p[g]]-v[index,p[a0]]
    start=margin(logits['same'])
    results=dict(pairs=count(eligible),strict=count(strict[::2]),arms={})
    hits={}
    for k,m in ids.items():
        hit=m==y[g]
        both=hits[k]=hit[::2]&hit[1::2]
        value=margin(logits[k])-start
        results['arms'][k]=dict(way=count(ok&hit),both=count(eligible&both),raw=count(both),
                                 strict=count(strict[::2]&both),remain=count(ok&(m==y[a0])),
                                 gain=float(value[ok].mean()))
    results['versus']={k:cmp(hits['one'],hits[k])for k in ('actual','matched','digits','linear','negative')}
    def geometry(method,keep):
        info={}
        for k,u in t[method]['angles'].items():
            a,b,c=np.asarray(u)[keep].T
            info[k]=dict(norm=float(np.linalg.norm(a)/np.linalg.norm(b)),cos=float(c.mean()),
                       distance=float(np.sqrt(np.maximum(0,(a*a+b*b-2*c*a*b).sum())/(b*b).sum())))
        return info
    results['signals']=geometry('exchange',ok)
    assert results['signals']['actual']['cos']>.9999
    obs['exchange']=results
    qualified=correct[a].all(1)
    obs['four']=count(qualified)
    for method,labels,indx in [('forward',FORWARD,0),('verify',VERIFY,3)]:
        ids,scores=inspect(method,labels,a[:,indx])
        info=dict(arms={},signals=geometry(method,qualified))
        if method=='verify':
            assert np.array_equal(ids['restore'],ids['same'])
            assert np.array_equal(scores['restore'],scores['same'])
        for k,m in ids.items():
            match=m[:,None]==y[a]
            assert (match.sum(1)<=1).all()
            info['arms'][k]=dict(zip('BLRJ',match[qualified].sum(0).tolist()),raw=count(match[:,3]))
        comp=ci(r[:,0],qualified,9103)
        info['versus']={k:comp(ids['one']==y[a[:,3]],ids[k]==y[a[:,3]]) for k in
             (['additive','whole','mixed','digits','wrong']if method=='forward'else ['delete','negative'])}
        obs[method]=info
    return obs

def save(stem,rows):
    file=ROOT.parent/'tables'/('sep_'+stem+'.tex')
    file.write_text(''.join(' & '.join(map(str,r))+r' \\'+'\n'for r in rows))

def tables(stats):
    data=[stats[label(k,i,p)]for k,s in LAYERS.items()for i in s for p in PREFIXES]
    def pct(v):return f'{100*v:.1f}'
    def text(v):return f'{v:.2f}'
    out=[]
    for key,t in stats.items():
        a=t['exchange']
        k,i,p=key.split('_')
        sig=a['signals']['one']
        row=[dict(q25='2.5',q35s='3.5',q4='4')[k],i,'O'if p=='original'else 'F',a['pairs'],a['strict']]
        q=a['arms']['one']
        ci=a['versus']['matched']
        row+=[q[key]for key in ('way','both','strict','raw')]+[text(q['gain']),text(sig['norm']),text(sig['cos'])]
        row+=[ci['gain'],ci['loss'],*map(pct,ci['interval'])]
        out.append(row)
    save('summary',out)
    names={'same':'Original','whole':'Entire','delete':'Remove','actual':'Measured',
         'prior_control':'Matched facts','prior_size':'Matched size','one':'Separate','zero':'Zero',
         'two':'Two','avg':'Mean','ten':'Ten','left':'Measured L','right':'Measured R',
         'tens':'Tens','units':'Units','digits':'Digits','number_l':'Numeric L','number_r':'Numeric R',
         'linear':'Both numeric','left_gate':'Gate L','right_gate':'Gate R','size':'Rescale',
         'control':'Control','matched':'Size control','negative':'Reverse'}
    assert set(names)==set(EXCHANGE)
    save('exchange',[[names[k],*[v for t in data for v in [t['exchange']['arms'][k]['both'],
                 text(t['exchange']['arms'][k]['gain'])]]]for k in EXCHANGE])
    names.update(same='Original',sum='Additive',mixed='Additive + C',left='Left alone',right='Right alone',
                 additive='Omit cross',actual_l='Measured L',actual_r='Measured R',wrong='Reverse cross',
                 restore='Restore')
    out=[['Eligible',*[t['four']for t in data]]]
    for method,arms in [('forward',FORWARD),('verify',VERIFY)]:
        for k in arms:out.append([names[k],*[t[method]['arms'][k]['J']for t in data]])
        if method=='forward':out.append([r'\multicolumn{9}{c}{Starting from J}'])
    save('forward',out)
    values=[]
    for name in ('one','left','right','digits','linear'):
        values.append([names[name]if name not in ('left','right')else ('Measured L'if name=='left'else'Measured R'),
                *[v for t in data for v in [text(t['exchange']['signals'][name]['cos']),
                   text(t['exchange']['signals'][name]['norm'])]]])
    save('angles',values)

def main(partial=False):
    stats={}
    for key,levels in LAYERS.items():
        for level in levels:
            for prefix in PREFIXES:
                tag=label(key,level,prefix)
                if partial and not (DATA/(tag+'.json.gz')).exists():continue
                v=stats[tag]=score(key,level,prefix)
                x=v['exchange']
                print(tag,x['pairs'],[x['arms'][q]['both']for q in ['actual','one','control','matched','digits','linear']],
                      v['four'],[v['forward']['arms'][q]['J']for q in ['whole','one','additive','mixed','sum']])
    if len(stats)==8:tables(stats)
    (ROOT/'results.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main('--partial'in sys.argv)

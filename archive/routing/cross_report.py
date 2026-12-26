"""Validate the compositional predictions and compare them with every other corner."""
import numpy as np
from plan import PREFIX,directed
from cross_plan import cases,designs,quartet

def exact(tokens,values):
    out=[]
    for x,v in zip(tokens,values):
        words=[]
        for target in v:
            lab=[15+int(c) for c in str(target)]+[198]
            words.append((x[:,:len(lab)]==lab).all(-1))
        out.append(np.stack(words,1))
    return np.stack(out)
def count(mask):return int(mask.sum())
def measure(data,load,table):
    o=load('cross')
    assert o['rows']==cases() and o['plans']==designs()
    assert o['prefix']==PREFIX and o['meta']==load('switch')['meta']
    names=list(o['plans'])
    y=np.array(o['ids'])
    ref=np.array(o['clean'])
    assert y.shape==(2156,len(names),4)and ref.shape==(2156,4,4)
    v=np.array([quartet(n,b,d,a,c)for n,b,d,a,c,m,f in o['rows']])
    assert np.all(np.diff(np.sort(v,axis=1),axis=1)>0)
    ordinary=exact(ref,v)
    native=ordinary.diagonal(axis1=1,axis2=2).all(-1)
    h=exact(y,v)
    assert not (h.sum(-1)>1).any()
    assert np.array_equal(y[:,0],y[:,names.index('foreign_sham_none')])
    assert np.array_equal(y[:,0],y[:,names.index('match_sham_none')])
    independent=native&h[:,0,0]
    w=np.all((v>=10)&(v<=99),axis=1)
    dirs=np.arange(len(y))%4
    groups=[('overall',np.ones(len(y),bool)),('short',w)]+[(str(i),dirs==i)for i in range(4)]
    out={}
    def ix(src,op,right):
        key=src+'_'+op+'_'+right
        return names.index(key)
    for label,z in groups:
        ok=independent&z
        r=out[label]=dict(n=count(ok),total=count(z),native=count(z&native),
                   discrepancy=count(z&(h[:,0,0]!=ordinary[:,0,0])),scores={},joint={})
        for j,k in enumerate(names):
            hits=h[:,j]
            r['scores'][k]={name:[count(flag&x)for x in hits.T] for name,flag in [('eligible',ok),('raw',z)]}
            src,o1,r1=o['plans'][k]
            if o1 in ('none','hold')or r1=='none':continue
            left=h[:,ix(src,o1,'none'),1]
            right=h[:,ix(src,'none',r1),2]
            joint=hits[:,3]
            r['joint'][k]=dict(left=count(ok&left),right=count(ok&right),both=count(ok&left&right),
                             joint=count(ok&joint),all_three=count(ok&left&right&joint),raw=count(z&joint),
                             base=count(ok&hits[:,0]),operator=count(ok&hits[:,1]),digit=count(ok&hits[:,2]))
    names0={'M':'M0','pair':'B16 pair','heads':'B14 pair','delta':'B14 difference','seven':'B16.H7','eight':'B16.H8'}
    rows=[]
    for k,a in out['overall']['joint'].items():
        src,i,j=o['plans'][k]
        rows.append([src.capitalize(),names0[i],names0[j],*[a[c] for c in ('left','right','both','joint','all_three','base','operator','digit','raw')],
                     out['short']['joint'][k]['joint']])
    table('cross',rows)
    out['overlap']=dict(all_directions=int(independent.reshape(-1,4).all(1).sum()))
    return out

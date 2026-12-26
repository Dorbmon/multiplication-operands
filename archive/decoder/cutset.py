"""Generate from two independent sources with a subset of 1,344 input reads."""
import argparse
from pathlib import Path

import numpy as np

from from_weights import Full,default_weights,encode,grouped,norm,show,GROUP
from chain import PROMPTS
from settings import development

ROLES='TUOR'
SITES=24*14
SHAPE=(24,14,4)
BUDGET=np.array([j.bit_count() for j in range(16)])
REDUCTIONS={f'p{v}':v/100000 for v in (50000,75000,90000,95000,99000,99900,99990,99999)}
SMALL=(4,8,16,32,64,128)


def solve(errors):
    """Minimum squared error for each total number of enabled reads."""
    costs=np.array(errors).reshape(SITES,16)
    assert np.isfinite(costs).all() and costs.min()==0 and (costs[:,-1]==0).all()
    prev=np.zeros(1)
    saved=[]
    for row in costs:
        step=np.full((16,len(prev)+4),np.inf)
        for p,width in enumerate(BUDGET):
            step[p,width:width+len(prev)]=prev+row[p]
        prev=step.min(0)
        # Ties prefer smaller masks starting at the latest head.
        saved.append(step.argmin(0))
    keys=np.arange(SITES*4+1)
    assert len(prev)==len(keys) and prev[0]>0 and prev[-1]==0
    budgets={k:int(np.flatnonzero(prev<=(1-f)*prev[0])[0]) for k,f in REDUCTIONS.items()}
    budgets.update({f'b{k}':k for k in SMALL})
    rem=keys.copy()
    choices=np.zeros((len(keys),SITES),dtype='u1')
    for i in reversed(range(SITES)):
        picks=saved[i][rem]
        choices[:,i]=picks
        rem-=BUDGET[picks]
    assert not rem.any() and np.array_equal(BUDGET[choices].sum(1),keys)
    assert np.allclose(costs[np.arange(SITES),choices].sum(1),prev,rtol=1e-10,atol=1e-12)
    return prev,budgets,{k:choices[j].tolist() for k,j in budgets.items()}


def mask(values):
    z=np.array(values)
    assert z.shape==(336,) and 0<=z.min()<=z.max()<16
    return ((z.reshape(24,14,1)>>np.arange(4))&1).astype(bool)


def ablations(keep):
    blocks,heads,roles=np.indices(SHAPE)
    mid=blocks==16
    right=roles==3
    pair=mid&right&((heads==7)|(heads==8))
    early=right&(((blocks==10)&(heads==4))|((blocks==14)&(heads==13)))
    return {
        'drop16':keep&~mid,'only16':keep&mid,
        'only78':keep&(~right|pair),'no78':keep&~pair,
        'no7':keep&~(mid&right&(heads==7)),'no8':keep&~(mid&right&(heads==8)),
        'left8':keep&~(mid&(heads==8)&(roles<2)),
        'early2':keep&~early,'early':keep&~(right&(blocks<16)),
        'late':keep&~(right&(blocks>16))}


def plans(choices):
    full=np.ones(SHAPE,bool)
    opts={'all':full,'constant':~full,**{k:mask(x) for k,x in choices.items()}}
    for k in ('p99000','p99900'):opts['rest_'+k]=~opts[k]
    for k in ('all','p99900'):
        opts.update({k+'_'+t:s for t,s in ablations(opts[k]).items()})
    assert len(opts)==38
    return opts


def prefix(model,tokens):
    """Process a batch of prefixes of exactly the supplied length."""
    width=len(model.prefix)
    ids=np.array([encode(s) for s in tokens])
    memory=model.allocate(len(tokens))
    memory[...,:width,:]=model.fixed[...,:width,:]
    for step,t in enumerate(ids.T,width):model.step(memory,step,t)
    return memory[...,width:width+ids.shape[1],:].copy()


class Bank:
    """Build the multiplier table only on development. Left prefixes stop at the sign."""
    def __init__(self,model):
        self.m=model
        self.start=len(model.prefix)
        rows=development()
        assert len(rows)==261 and rows==[[n,b] for n in sorted({r[0] for r in rows}) for b in range(1,10)]
        raw=prefix(model,[f'{n}*{b}' for n,b in rows])
        assert raw.shape==(24,2,261,2,4,64)
        self.constant=raw.mean(2,dtype=np.float64).astype('f4')
        right=raw[...,3,:].reshape(24,2,29,9,2,64)
        self.right=right.mean(2,dtype=np.float64).astype('f4')
        self.left={}

    def supply(self,inputs):
        left,b=np.array(inputs,dtype=int).T
        assert ((10<=left)&(left<=99)&(1<=b)&(b<=9)).all()
        add=sorted(set(left.tolist())-set(self.left))
        if add:
            memory=prefix(self.m,[f'{n}*' for n in add])
            assert memory.shape==(24,2,len(add),2,3,64)
            for j,n in enumerate(add):self.left[n]=memory[:,:,j].copy()
        # Neither source can access the other requested input.
        x=np.stack([self.left[n] for n in left],2)
        y=self.right.take(b-1,axis=2)
        return np.concatenate((x,y[...,None,:]),axis=4)

    def decode(self,source,active,measure=None):
        m=self.m
        n=source.shape[2]
        off=self.start
        memory=m.allocate(n)
        memory[...,:off,:]=m.fixed[...,:off,:]
        memory[...,off:off+4,:]=source
        path=Restricted(self.constant,active,off,measure)
        ids=np.full(n,28)
        tokens,gaps=[],[]
        for step in range(4):
            x=m.step(memory,off+4+step,ids,path=path)
            logits=norm(x,m.gain)@m.embed.T
            ids=logits.argmax(-1)
            peak=logits[np.arange(n),ids].copy()
            logits[np.arange(n),ids]=-np.inf
            gaps.append(peak-logits.max(-1))
            tokens.append(ids)
        return np.stack(tokens,1),np.stack(gaps,1)


class Restricted:
    def __init__(self,constant,active,off,measure=None):
        assert active.shape==SHAPE and active.dtype==bool
        self.constant=constant
        self.active=active
        self.off=off
        self.measure=measure

    def head(self,z,pos,q,cache,h):
        use=self.active[z]
        off=self.off
        x=cache[z,:,:,:,:pos+1]
        if self.measure is not None:
            assert use.all()
            self.measure(z,pos-off-4,q,x,h)
        if use.all():return h
        if (use[:7]==use[0]).all() and (use[7:]==use[7]).all():
            a=x.copy()
            window=a[...,off:off+4,:]
            window[:]=np.where(use[::7,:,None],window,self.constant[z,:,None])
            return grouped(q,*a)[0]
        # Only the four positions are restricted. Recompute the full
        # normalization for every head, including the current position.
        a=x.take(GROUP,2)
        window=a[...,off:off+4,:]
        window[:]=np.where(use[...,None],window,self.constant[z].take(GROUP,1)[:,None])
        k,v=a
        energy=(q[:,:,None]@k.swapaxes(-1,-2))*np.float32(.125)
        p=np.exp(energy-energy.max(-1,keepdims=True))
        p/=p.sum(-1,keepdims=True)
        return (p@v).squeeze(2)

    def mlp(self,z,pos,w,x,write):return write


class Errors:
    def __init__(self,bank,by_case=None):
        self.errors=np.zeros((4,24,14,16))
        self.seen=np.zeros((4,24),int)
        self.bank=bank
        self.by_case=by_case
        self.columns=[w['self_attn.o_proj.weight'].astype('f8').reshape(896,14,64).transpose(1,0,2)
                      for w in bank.m.layers]
        self.gram=[w.transpose(0,2,1)@w for w in self.columns]
        self.worst=0.

    def __call__(self,z,step,q,x,h):
        off=self.bank.start
        self.seen[step,z]+=len(q)
        outputs=[]
        for bits in range(16):
            a=x.copy()
            for role in range(4):
                if bits>>role&1:continue
                a[...,off+role,:]=self.bank.constant[z,:,None,:,role,:]
            outputs.append(grouped(q,*a)[0])
        assert np.array_equal(outputs[-1],h)
        diff=(np.asarray(outputs,dtype='f8')-h).transpose(2,0,1,3).reshape(14,-1,64)
        cost=(diff*(diff@self.gram[z])).sum(2)
        direct=((diff[:,::101]@self.columns[z].transpose(0,2,1))**2).sum(2)
        self.worst=max(self.worst,float(np.max(np.abs(direct-cost[:,::101]))))
        assert np.allclose(direct,cost[:,::101],rtol=1e-10,atol=1e-12)
        self.errors[step,z]+=cost.reshape(14,16,-1).sum(2)
        if self.by_case is not None:
            assert self.seen[step,z]==len(q)
            self.by_case[step,:,z]=cost.reshape(14,16,-1).transpose(2,0,1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('left',type=int)
    p.add_argument('right',type=int)
    p.add_argument('--weights',type=Path,default=default_weights())
    p.add_argument('--prefix',choices=list(PROMPTS),default='original')
    p.add_argument('--plan',default='all')
    a=p.parse_args()
    import json
    settings=Path(__file__).with_name('data')/'cutset_dev.json.gz'
    if a.plan=='all':use=np.ones(SHAPE,bool)
    else:
        import gzip
        choices=plans(json.load(gzip.open(settings))['choices'])
        if a.plan not in choices:p.error('Unknown plan. Use one of '+', '.join(choices))
        use=choices[a.plan]
    if not (10<=a.left<=99 and 1<=a.right<=9):p.error('Use 10 to 99 and 1 to 9')
    bank=Bank(Full(a.weights,PROMPTS[a.prefix]))
    source=bank.supply([[a.left,a.right]])
    ids,_=bank.decode(source,use)
    print(f"{use.sum()} input connections")
    print(show(ids[0]))


if __name__=='__main__':main()

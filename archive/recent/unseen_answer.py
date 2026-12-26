"""Direct T-to-U changes and delivery of just the resulting block-15 value."""
import sys,time
from unittest.mock import patch
import numpy as np
import torch
from unseen_plan import FOLDS,fold,masks
from attribution_plan import unpack
from routes_answer import Use
from left_plan import panel
from fixed_plan import grid
from tap_plan import foil
from tap import module
from fixed_input import decode
from runtime import Model,archive
from scoring import load
from batches import Resume

def groups(q,u):
    g=q['folds'][str(u)]['gradients']
    return masks(np.array(g['all']).mean(0),np.array(g['few']).mean(0),q['offsets'])

class Unit(Use):
    def __init__(self,s,q):
        self.s=s
        self.labels=list(groups(q,FOLDS[0]))
        self.names=['B','X','Y','J','sham','actual','pair']+self.labels
        self.site=q['site']
        self.ix={}
        chunks=[]
        for u in FOLDS:
            o=q['folds'][str(u)]
            assert self.labels==o['labels']
            chunks.append(torch.from_numpy(unpack(o['packed'],o['shape'])))
            for r in o['rows']:
                assert fold(r[0])==u and tuple(r)not in self.ix
                self.ix[tuple(r)]=len(self.ix)
        self.table=torch.cat(chunks).to('cuda',dtype=torch.bfloat16)
        assert self.table.shape[:2]==(300,2+len(self.labels))

class Lag:
    def __init__(self,s,q):
        self.s=s
        self.site=q['site']
        self.labels=list(groups(q,FOLDS[0]))
        self.spec={u:groups(q,u)for u in FOLDS}
        self.names=['base','target']+self.labels
        self.where=s.r-2
        self.features={}
        self.index={int(k):(lo,hi)for k,(lo,hi)in q['offsets'].items()}
        mask=np.zeros((len(FOLDS),len(self.labels),q['width']),dtype=bool)
        for j,u in enumerate(FOLDS):
            for k,name in enumerate(self.labels):mask[j,k,self.spec[u][name]]=True
        self.mask=torch.from_numpy(mask).to('cuda')
        self.mod=module(s)
        self.fn=self.mod.causal_conv1d_forward
    def group(self,x):return x.unflatten(0,(len(self.names),self.n))
    def conv(self,conv,h,cache,i,*args,**kw):
        old=self.fn(conv,h,cache,i,*args,**kw)
        assert cache is None
        if i>=self.site:return old
        self.seen.append(i)
        lo,hi=self.index[i]
        size=hi-lo
        assert conv is self.s.layers[i].linear_attn.conv1d
        assert size==self.s.layers[i].linear_attn.value_dim
        tmp=h.clone()
        v=self.group(tmp)[:,:,-size:,self.where-1]
        v[2:]=torch.where(self.active[:,:,lo:hi],v[1:2],v[:1])
        new=self.fn(conv,tmp,cache,i,*args,**kw)
        y=old.clone()
        y[:,-size:,self.where]=new[:,-size:,self.where]
        assert torch.equal(y[:self.n*3],old[:self.n*3])
        return y
    def run(self,rows):
        self.n=len(rows)
        targets=[(10*foil(n//10)+n%10,b)for n,b in rows]
        x=self.s.batch(rows).repeat(len(self.names),1)
        self.group(x)[1]=self.s.batch(targets)
        self.active=self.mask[[FOLDS.index(fold(n))for n,b in rows]].transpose(0,1)
        self.seen=[]
        with patch.object(self.mod,'causal_conv1d_forward',self.conv):
            y=self.group(decode(self.s,x))
        assert self.seen==4*list(self.index) and torch.equal(y[0],y[2])
        return {k:y[j].tolist()for j,k in enumerate(self.names)},[]
@torch.inference_mode()
def main(bs,stages):
    s=Model('q35s')
    q=load('q35s_unseen')
    assert q['meta']==s.meta()
    for tag in stages:
        key='q35s_unseen_'+tag
        if tag=='live':
            test=grid()
            exp=Lag(s,q)
        else:
            assert tag=='value'
            test=panel()
            exp=Unit(s,q)
        out=dict(meta=s.meta(),bs=bs,site=exp.site,plans=exp.labels,cases=test,ids={},diff=[])
        resume=Resume(key,out,['unseen_answer','unseen','unseen_plan','attribution_plan','attribution',
                    'tap','tap_plan','routes_answer','left_plan','fixed_plan','fixed_input'])
        for j in range(0,len(test),bs):
            part=test[j:j+bs]
            ids,err=resume(j,lambda:exp.run(part))
            for k,v in ids.items():out['ids'].setdefault(k,[]).extend(v)
            out['diff'].extend(err)
            if j%(5*bs)==0:print(tag,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        archive(key,out)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2:])

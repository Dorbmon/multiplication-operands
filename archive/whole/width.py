"""Free generation on mixed demonstrations with a two-digit multiplier."""
import sys
import time
import torch

from run import Model,hooks,archive
from role_plan import KEYS,PREFIX,cases,fact,LONG,M
from scheme import Local,load,selection


class Score:
    def __init__(self,s):
        self.s=s
        self.block=s.layers[34]
        self.order=LONG+('ref_pair','ref_held')
        self.index={k:j for j,k in enumerate(self.order)}
        self.e=len(s.encode(PREFIX+'34*43'))
        self.r=self.e-1
        self.rest=[v for v in range(40) if v not in M]

    def split(self,h):return h.unflatten(0,(len(self.order),self.n))

    def swap(self,h,label):
        z=self.split(h.clone())
        z[self.index[label],:,self.r]=z[1,:,self.r]
        return z.flatten(0,1)

    def value(self,m,a,h):
        z=self.split(h.clone())
        for k in ('sham','v','pair','held'):
            z[self.index[k],:,self.r]=z[int(k!='sham'),:,self.r]
        return z.flatten(0,1)

    def output(self,m,a):
        z=self.split(a[0].clone()).unflatten(-1,(40,64))
        for k in ('sham','v','pair','held'):
            z[self.index[k],:,self.r]=z[0,:,self.r]
        z[self.index['pair'],:,self.e:,self.rest]=z[self.index['ref_pair'],:,self.e:,self.rest]
        return (z.flatten(-2).flatten(0,1),)

    def receiver(self,m,a,h):
        z=self.split(h.clone())
        z[self.index['held'],:,self.e:]=z[self.index['ref_held'],:,self.e:]
        return z.flatten(0,1)

    def run(self,rows):
        self.n=len(rows)
        inputs=[[[*self.s.encode(PREFIX+fact('wide',n,x)[0])] for x in (b,d)] for n,b,d in rows]
        assert all(len(p)==self.e+1 and [j for j,(u,v) in enumerate(zip(p,q)) if u!=v]==[self.r] for p,q in inputs)
        raw=torch.tensor(inputs,device='cuda').transpose(0,1)
        ids=raw[0].repeat(len(self.order),1)
        self.split(ids)[1]=raw[1]
        a=self.block.self_attn
        with hooks() as put:
            put(self.block,lambda m,t:(self.swap(t[0],'before'),*t[1:]),pre=True)
            put(self.block,lambda m,t,h:self.swap(h,'after'))
            put(a.v_proj,self.value)
            put(a.o_proj,self.output,pre=True)
            put(self.block.mlp,self.receiver)
            for _ in range(5):
                z=self.split(self.s.m(ids,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1))
                for k in ('pair','held'):z[self.index['ref_'+k]]=z[self.index[k]]
                ids=torch.cat([ids,z.reshape(-1,1)],1)
        out=self.split(ids)[:len(LONG),:,self.e+1:]
        assert torch.equal(out[0],out[2]) and torch.equal(out[0],out[3])
        return out.transpose(0,1).tolist()


@torch.inference_mode()
def main(key,bs=11):
    assert key in KEYS
    dev=Local(load(key,'dev'))
    assert dev.select()['split']==dev.select()['edge']==34
    chosen=selection(dev,Local(load(key,'heads')))[34]
    assert set(chosen['order'][:2])==set(M) and chosen['receiver']==34
    s=Model(key)
    batch=Score(s)
    rows=cases()
    ids=[]
    tokens=[]
    for n,b,d in rows:
        entry=[]
        for a in (b,d):
            prompt,y=fact('wide',n,a)
            p=s.encode(PREFIX+prompt)
            t=s.encode(str(y)+'\n')
            assert s.encode(PREFIX+prompt+str(y)+'\n')==p+t
            assert len(t)==3 and t[-1:]==s.nl
            entry.append([p,t])
        tokens.append(entry)
    for j in range(0,len(rows),bs):
        ids.extend(batch.run(rows[j:j+bs]))
        print(key,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    def decode(t):return s.t.decode(t,skip_special_tokens=False)
    vocab=sorted({i for obs in ids for arm in obs for i in arm}|
                 {i for row in tokens for case in row for a in case for i in a})
    table={str(i):decode([i]) for i in vocab}
    text=[[decode(arm) for arm in obs] for obs in ids]
    archive(key,'wide',dict(meta=dict(s.meta(),prefix=PREFIX),bs=bs,cases=rows,names=LONG,ids=ids,
                            tokens=tokens,vocab=table,text=text))


if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))

"""Revisit the 160 matched-product donor pairs around each model's natural break."""
import itertools
import json
import time
import sys
import torch
from runtime import Model,HERE,archive
from scoring import Scores,load
from interchange import hooks

def panel():
    return json.loads((HERE.parent/'extension/0_mul.json').read_text())['cases']

class Pairs:
    def __init__(self,s,i):
        self.s=s
        self.layer=i
        self.l=s.layers[i]
        a=self.l.self_attn
        self.v=a.v_norm if hasattr(a,'v_norm') else a.v_proj
        self.o=a.o_proj
        self.roles=['clean','identity','before','after','delay','rescue','restore','edge','donor']
        self.ix={k:i for i,k in enumerate(self.roles)}
        self.r=s.r
        self.e=s.e
        self.facts=list(itertools.product(range(1,10),repeat=2))
        self.lookup={v:k for k,v in enumerate(self.facts)}
        self.bank=self.capture()

    def generate(self,x):
        # Four free argmaxes suffice for all predicted integers, plus newline.
        for i in range(4):
            scores=self.s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1]
            x=torch.cat([x,scores.argmax(-1,keepdim=True)],1)
        return x[:,-4:]

    def capture(self):
        bank={}
        x=self.s.batch(self.facts)
        assert x.shape[1]==self.s.e
        def keep(k,x):
            if k not in bank:bank[k]=x[:,-2:].clone()
        with hooks() as add:
            add(self.l,lambda m,a:keep('pre',a[0]),pre=True)
            add(self.l,lambda m,a,h:keep('post',h))
            add(self.v,lambda m,a,h:keep('v',h))
            bank['clean']=self.generate(x).tolist()
        return bank

    def generate_pairs(self,cases):
        items=[(f['base'],f['local'],d) for f in cases for d in f['donors']]
        native=self.s.batch([tuple(f) for f,t,d in items])
        x=native.repeat(len(self.roles),1)
        local=[self.lookup[tuple(l)] for f,l,d in items]
        donor=[self.lookup[tuple(d)] for f,l,d in items]
        r=self.r
        sl=slice(self.r,self.e+1)
        k=self.ix
        def group(x):return x.unflatten(0,(len(self.roles),len(items)))
        def delta(name):
            rows=self.bank[name]
            return rows[donor].float()-rows[local].float()
        early,late=delta('pre'),delta('post')
        def plus(z,which,diff):
            j=k[which]
            z[j,:,sl]=(z[j,:,sl].float()+diff).to(z.dtype)
        def pre(m,a):
            z=group(a[0].clone())
            plus(z,'before',early)
            plus(z,'restore',early)
            plus(z,'identity',0.)
            return (z.flatten(0,1),*a[1:])
        def value(m,a,h):
            z=group(h.clone())
            z[k['restore'],:,r]=z[k['clean'],:,r]
            for label in ('rescue','edge'):z[k[label],:,r]=z[k['before'],:,r]
            z[k['donor'],:,r]=self.bank['v'][donor,0]
            return z.flatten(0,1)
        def out(m,a):
            z=group(a[0].clone())
            # The source query at the multiplier itself stays in its own
            # world. Later queries retain their own Q,K and gates.
            z[k['restore'],:,r]=z[k['before'],:,r]
            for label in ('rescue','edge','donor'):z[k[label],:,r]=z[k['clean'],:,r]
            return (z.flatten(0,1),)
        def post(m,a,h):
            z=group(h.clone())
            plus(z,'after',late)
            for label in ('delay','rescue'):plus(z,label,early)
            return z.flatten(0,1)
        with hooks() as add:
            add(self.l,pre,pre=True)
            add(self.v,value)
            add(self.o,out,pre=True)
            add(self.l,post)
            y=group(self.generate(x))
        assert torch.equal(y[k['clean']],y[k['identity']])
        return {name:y[v].tolist() for name,v in k.items()}

@torch.inference_mode()
def main(key,bs):
    s=Model(key)
    dev=Scores(load(key+'_dev'))
    i=dev.select()['full']
    exp=Pairs(s,i)
    cs=panel()
    result=dict(meta=s.meta(),site=i,cases=cs,facts=exp.facts,isolated=exp.bank['clean'],arms={},bs=bs)
    for j in range(0,len(cs),bs):
        y=exp.generate_pairs(cs[j:j+bs])
        for a,v in y.items():result['arms'].setdefault(a,[]).extend(v)
        print(key,i,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(key+'_paired',result)

if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 10)

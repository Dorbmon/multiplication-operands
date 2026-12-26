"""Independent greedy replay of frozen test interventions from bare prompts.

At each step the model sees its own earlier tokens. No answer, target length,
or digit restriction is supplied to the network. The matched reference rows
are given the treated tokens but retain the original multiplier.
"""
import sys,os
from batches import Resume
import time
from contextlib import contextmanager
import torch
from runtime import Model,archive
from panel import sample
from scoring import Scores,load,rank_heads
from interchange import hooks

class Greedy:
    def __init__(self,s,dev,selected):
        self.s=s
        self.site=dev.select()['edge']
        self.split=dev.select()['split']
        self.receiver=selected[self.site]['receiver']
        order=selected[self.site]['order']
        self.primary={'best':order[:1],'second':order[1:2],'pair':order[:2],'rest':order[2:],
                      'v':None,'vE':None,'vL':None,'vM':None}
        self.names=['clean','target','before','after','temporary','suffix_pre','suffix_post','rescue']+list(self.primary)
        self.mates=['best','second','pair','rest','vE','vL','vM']
        self.keys=self.names+['ref_'+k for k in self.mates]
        self.ix={k:i for i,k in enumerate(self.keys)}
        self.roles={self.site:list(self.primary)}
        self.roles.setdefault(self.split,[]).append('rescue')
        self.dim=dev.o['dims']
        self.r=s.r
        self.e=s.e
    def group(self,x):
        return x.unflatten(0,(len(self.keys),self.n))
    def pre(self,m,a):
        x=self.group(a[0].clone())
        for k in ['before','temporary']:
            x[self.ix[k],:,self.r]=x[1,:,self.r]
        sl=slice(self.r,self.e+1)
        x[self.ix['suffix_pre'],:,sl]=x[1,:,sl]
        return (x.flatten(0,1),*a[1:])
    def post(self,m,a,h):
        x=self.group(h.clone())
        x[self.ix['after'],:,self.r]=x[1,:,self.r]
        x[self.ix['temporary'],:,self.r]=x[0,:,self.r]
        for k in ['suffix_post','rescue']:
            x[self.ix[k],:,self.r:self.e+1]=x[1,:,self.r:self.e+1]
        return x.flatten(0,1)
    def replace_value(self,v):
        if self.i not in self.roles:return v
        z=self.group(v.clone())
        for k in self.roles[self.i]:z[self.ix[k],:,self.r]=z[1,:,self.r]
        return z.flatten(0,1)
    def output(self,m,a):
        idx=self.ix
        z=self.group(a[0].clone()).unflatten(-1,(-1,self.dim[self.i]))
        for k in self.roles[self.i]:
            j=idx[k]
            # The causal prefix through R is common to all base rows.
            z[j,:,self.r]=z[0,:,self.r]
            if k in ['rescue','v','vM']:continue
            ref=z[idx['ref_'+k]]
            if k=='vE':
                z[j,:,self.e+1:]=ref[:,self.e+1:]
            elif k=='vL':
                z[j,:,self.e]=ref[:,self.e]
            else:
                other=[h for h in range(z.size(-2)) if h not in self.primary[k]]
                z[j,:,self.e:,other]=ref[:,self.e:,other]
        return (z.flatten(0,1).flatten(-2),)
    def mlp(self,m,a,h):
        z=self.group(h.clone())
        z[self.ix['vM'],:,self.e:]=z[self.ix['ref_vM'],:,self.e:]
        return z.flatten(0,1)
    @contextmanager
    def patches(self):
        with hooks() as add:
            functions={}
            for i,l in enumerate(self.s.layers):
                def start(m,a,i=i):self.i=i
                add(l,start,pre=True)
                if i==self.split:
                    add(l,self.pre,pre=True)
                    add(l,self.post)
                if i==self.receiver:add(l.mlp,self.mlp)
                if i not in self.roles:continue
                if hasattr(l,'linear_attn'):
                    att=l.linear_attn
                    mod=sys.modules[type(att).__module__]
                    functions[mod]=mod.torch_chunk_gated_delta_rule
                    out=att.out_proj
                else:
                    att=l.self_attn
                    hook=att.v_norm if hasattr(att,'v_norm') else att.v_proj
                    add(hook,lambda m,a,h:self.replace_value(h))
                    out=att.o_proj
                add(out,self.output,pre=True)
            def make(fn):
                def wrapper(q,k,v,*args,**kw):
                    return fn(q,k,self.replace_value(v),*args,**kw)
                return wrapper
            try:
                for mod,fn in functions.items():mod.torch_chunk_gated_delta_rule=make(fn)
                yield
            finally:
                for mod,fn in functions.items():mod.torch_chunk_gated_delta_rule=fn

    def generate(self,pairs,steps=4):
        self.n=len(pairs)
        b=self.s.batch([(n,b) for n,b,d in pairs])
        t=self.s.batch([(n,d) for n,b,d in pairs])
        x=b.repeat(len(self.keys),1)
        self.group(x)[1]=t
        with self.patches():
            for j in range(steps):
                answer=self.s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1)
                y=self.group(answer)
                for k in self.mates:y[self.ix['ref_'+k]]=y[self.ix[k]]
                x=torch.cat([x,y.reshape(-1,1)],1)
        ids=self.group(x)[:,:,self.e+1:]
        return {k:ids[i].tolist() for i,k in enumerate(self.names)}

@torch.inference_mode()
def main(key,bs=8):
    model=Model(key)
    dev=Scores(load(key+'_dev'))
    selected=rank_heads(dev,Scores(load(key+'_heads')))
    greedy=Greedy(model,dev,selected)
    cases=sample('test')
    out=dict(meta=model.meta(),pairs=cases,site=greedy.site,split=greedy.split,
             receiver=greedy.receiver,selected=selected,bs=bs,ids={})
    tag=key+("_vendor_free" if key=="q4" and os.getenv("Q4_VENDOR") else "_free")
    stage=Resume(tag,out,["free","scoring"])
    for j in range(0,len(cases),bs):
        part=cases[j:j+bs]
        ids=stage(j,lambda:greedy.generate(part))
        for k,v in ids.items():out['ids'].setdefault(k,[]).extend(v)
        print(key,j,len(part),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(tag,out)

if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 8)

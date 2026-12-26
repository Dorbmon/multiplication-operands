"""Decompose the effect of a hundreds token on a single downstream neuron."""
import gzip,json,time
import numpy as np
import torch
from short import Model,Batch,metadata,archive,chunks,DATA,NEW,FRESH,TRAIN
from receiver_plan import rows
from query_plan import plans,selected

def merge(items):
    return {k:sum([x[k] for x in items],[])for k in items[0]}

class Probe:
    def __init__(self,s,ps,channel):
        b=self.b=Batch(s,ps)
        self.given=torch.as_tensor([n*d//100+15 for n,d in ps],device='cuda')
        self.end=b.r+2
        self.first=b.run(steps=1)
        self.n=len(ps)
        self.j=channel
        layer=s.layers[22]
        self.up=layer.mlp.up_proj.weight[channel].float()*layer.post_attention_layernorm.weight.float()
        self.gate=layer.mlp.gate_proj.weight[channel].float()*layer.post_attention_layernorm.weight.float()
        self.scales=layer.post_attention_layernorm.variance_epsilon
        self.heads=(self.up@layer.self_attn.o_proj.weight.float()).view(14,64)
    def get(self,h,change='',donor=None,heads=None,tape=False):
        b=self.b
        b.past.crop(self.end)
        b.i=1
        obs={}
        def config(t,add):
            layer=t.layers[22]
            a=layer.self_attn
            for pos in 'qkv':
                def rewrite(m,args,y,pos=pos):
                    if pos in change:
                        if pos=='q' and len(heads)<14:
                            z=y.clone().view(self.n,14,64)
                            z[:,heads]=donor[pos].view(self.n,14,64)[:,heads]
                            y=z.view_as(y)
                        else:y=donor[pos]
                    obs[pos]=y
                    return y
                add(getattr(a,pos+'_proj'),rewrite)
            if tape:
                def residual(m,args):obs['skip']=args[0][:,0].float()@self.up
                add(layer.input_layernorm,residual,pre=True)
                def after(m,args):
                    r=args[0][:,0].float()
                    rho=(r.square().mean(-1)+self.scales).rsqrt()
                    obs['B']=rho*torch.nn.functional.silu((r@self.gate)*rho)
                    obs['A']=r@self.up
                add(layer.post_attention_layernorm,after,pre=True)
                def collect(q,weight,all_heads,cache):
                    v=cache.values.index_select(1,b.group).float()
                    value=(v*self.heads[None,:,None,:]).sum(-1)
                    parts=weight*value
                    # Demonstrations, T, U, operator, R, E and first digit.
                    obs['by_head']=torch.cat([parts[:,:,:-6].sum(2,keepdim=True),parts[:,:,-6:]],2)
                    obs['projected']=(all_heads.float()*self.heads).sum(-1)
                t.value_edge(add,None,layer=22,collect=collect)
            def snapshot(m,args):obs['heads']=args[0]
            def channel(m,args):obs['z']=args[0][:,0,self.j].float()
            add(a.o_proj,snapshot,pre=True)
            add(layer.mlp.down_proj,channel,pre=True)
        scores=b.step(h[:,None],config)
        obs.update(y=scores.argmax(1),logits=scores[:,15:25].float())
        return obs

    def tables(self):
        measures={k:[] for k in 'qkv'}
        for j in range(1,9):
            q=self.get(torch.full_like(self.given,j+15))
            for k in measures:measures[k].append(q[k].float().sum(0))
        return {k:torch.stack(v)for k,v in measures.items()}

    def run(self,choice=None,book=None):
        digits=dict(correct=self.given,higher=(self.given+1).clamp_max(23),
                    lower=(self.given-1).clamp_min(16))
        v={k:self.get(z,tape=True)for k,z in digits.items()}
        a,b=v['higher'],v['lower']
        B=(a['B']+b['B'])/2
        A=(a['A']+b['A'])/2
        dz=a['z']-b['z']
        gain=A*(a['B']-b['B'])
        up=B*(a['A']-b['A'])
        skip=(a['skip']-b['skip'])*B
        heads=(a['by_head']-b['by_head'])*B[:,None,None]
        projected=(a['projected']-b['projected'])*B[:,None]
        t=dict(delta=dz,gate=gain,up=up,skip=skip,sources=heads,heads=projected,
               formula=dz-gain-up,precision=up-skip-heads.sum((1,2)))
        result={k:y.tolist()for k,y in t.items()}
        def record(label,x):
            for k in ('z','logits','y'):
                result[label+'_'+k]=x[k].tolist()
        for label,x in v.items():record(label,x)
        if book is not None:
            for key,(use_mean,types,where)in plans(choice['heads']).items():
                for label,h in digits.items():
                    src={p:book[p][h-16]for p in 'qkv'} if use_mean else v[label]
                    q=self.get(digits['correct'],types,src,where)
                    if key=='qkv':assert torch.equal(q['heads'],v[label]['heads'])
                    if not use_mean and label=='correct':
                        for k in ('z','logits','y'):assert torch.equal(q[k],v[label][k])
                    record(key+'_'+label,q)
        return result

@torch.inference_mode()
def main():
    ref=json.load(gzip.open(DATA/'history.json.gz'))
    channel=ref['channel']
    assert channel==3533
    bs=ref['bs']
    s=Model()
    parts=[]
    means=[]
    for ps in chunks(TRAIN,bs):
        t=Probe(s,ps,channel)
        means.append(t.tables())
        parts.append(t.run())
    book={k:(sum(o[k]for o in means)/len(TRAIN)).bfloat16() for k in 'qkv'}
    dev=merge(parts)
    choice=selected(dev,TRAIN)
    print('chosen',choice,time.ctime(),flush=True)
    result=dict(meta=metadata(),bs=bs,train=TRAIN,rows=rows('native'),channel=channel,dev=dev,choice=choice,panels={})
    for label,prompt in [('original',None),('new',NEW),('fresh',FRESH)]:
        if prompt:
            del t,s
            s=Model(prompt)
        parts=[]
        for i,ps in enumerate(chunks(result['rows'],bs)):
            t=Probe(s,ps,channel)
            y=t.run(choice,book)
            earlier=ref['panels'][label]['groups'][i]
            for mode in ('higher','lower','correct'):
                for k in ('z','logits'):
                    assert y[mode+'_'+k]==earlier[mode][k]
            parts.append(y)
            print(label,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        result['panels'][label]=dict(prefix=s.prefix,obs=merge(parts))
    archive(DATA/'query.json.gz',result)
if __name__=='__main__':main()
